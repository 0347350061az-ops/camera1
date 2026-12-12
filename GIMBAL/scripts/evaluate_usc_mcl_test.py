"""Evaluate detection on the untouched, sequence-disjoint USC MCL test videos."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from drone_detection import DroneDetector, SingleDroneLock

ARCHIVE = ROOT / 'data/datasets/external_usc_mcl_drone/source/usc_drone_001.zip'
TEST_SEQUENCES = ('Drone_test', 'Drone_test1')
LABEL_STRIDE = 15


def parse_box(line):
    values = [float(v.strip()) for v in line.replace('\t', ',').split(',')]
    return values if len(values) == 4 else [float(v) for v in line.split()]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    area_a = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return inter / max(1e-9, area_a+area_b-inter)


def match_one(gt, detections, threshold=.5):
    if not gt:
        return None
    best = max(detections, key=lambda d: iou(d['box'], gt[0]), default=None)
    return best if best and iou(best['box'], gt[0]) >= threshold else None


def score(records, confidence):
    tp = fp = fn = 0
    size = defaultdict(lambda: {'gt': 0, 'tp': 0})
    thresholds = (.25, .5, .7)
    curves = {threshold: [0, 0, 0] for threshold in thresholds}  # tp, fp, fn
    for record in records:
        gt = record['gt']
        candidates = [d for d in record['detections'] if d['score'] >= confidence]
        hit = match_one(gt, candidates)
        if gt:
            w, h = gt[0][2]-gt[0][0], gt[0][3]-gt[0][1]
            side = (w*h)**.5
            bucket = 'small_le_32px' if side <= 32 else 'medium_32_96px' if side <= 96 else 'large_gt_96px'
            size[bucket]['gt'] += 1
            if hit:
                size[bucket]['tp'] += 1
        tp += int(hit is not None)
        fp += max(0, len(candidates) - int(hit is not None))
        fn += int(bool(gt) and hit is None)
        for threshold in thresholds:
            candidates_t = [d for d in record['detections'] if d['score'] >= threshold]
            hit_t = match_one(gt, candidates_t)
            curves[threshold][0] += int(hit_t is not None)
            curves[threshold][1] += max(0, len(candidates_t)-int(hit_t is not None))
            curves[threshold][2] += int(bool(gt) and hit_t is None)
    return {
        'confidence': confidence, 'tp': tp, 'fp': fp, 'fn': fn,
        'precision': round(tp/max(1,tp+fp), 4),
        'recall_iou50': round(tp/max(1,tp+fn), 4),
        'false_positives_per_1000_labeled_frames': round(fp/max(1,len(records))*1000, 2),
        'recall_by_box_size_iou50': {
            key: {'ground_truth': val['gt'], 'tp': val['tp'],
                  'recall': round(val['tp']/max(1,val['gt']), 4)}
            for key, val in size.items()},
        'threshold_sweep': {
            str(threshold): {'tp': vals[0], 'fp': vals[1], 'fn': vals[2],
                             'precision': round(vals[0]/max(1, vals[0]+vals[1]), 4),
                             'recall_iou50': round(vals[0]/max(1, vals[0]+vals[2]), 4)}
            for threshold, vals in curves.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--confidence', type=float, default=.05)
    parser.add_argument('--image-size', type=int, default=960)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive = ZipFile(ARCHIVE)
    members = set(archive.namelist())
    detector = DroneDetector(args.weights, args.confidence, args.image_size)
    records, sequence_results = [], {}
    started = time.perf_counter()
    for sequence in TEST_SEQUENCES:
        ann_path = f'{sequence}/img/groundtruth_rect.txt'
        if ann_path not in members:
            raise FileNotFoundError(f'Untouched MCL test sequence missing: {ann_path}')
        annotation_rows = [parse_box(line) for line in archive.read(ann_path).decode('utf-8-sig').splitlines()
                           if line.strip()]
        images = {int(PurePosixPath(name).stem): name for name in members
                  if name.startswith(f'{sequence}/img/') and name.lower().endswith('.jpg')}
        lock = SingleDroneLock(max_misses=20)
        seq_records = []
        for row_index, (x, y, w, h) in enumerate(annotation_rows):
            frame_number = 1 + row_index * LABEL_STRIDE
            member = images.get(frame_number)
            if member is None:
                raise FileNotFoundError(f'{sequence}: annotation row {row_index} has no frame {frame_number}')
            encoded = np.frombuffer(archive.read(member), dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f'Cannot decode MCL test frame {member}')
            height, width = frame.shape[:2]
            gt = [] if (x, y, w, h) == (0.,0.,0.,0.) else [[x, y, min(width,x+w), min(height,y+h)]]
            raw = detector.detect(frame)
            stamp = (frame_number-1) / 15.
            if row_index == 0 and gt:
                lock.select(gt[0], frame)
            tracked = lock.update(raw, stamp, frame)
            rec = {'sequence': sequence, 'source_frame_1based': frame_number,
                   'timestamp_sec': round(stamp, 6), 'gt': gt,
                   'detections': [{'box': list(d['box']), 'score': float(d['score'])} for d in raw],
                   'tracked': list(tracked[0]['box']) if tracked else None}
            seq_records.append(rec)
            records.append(rec)
            if (row_index+1) % 50 == 0:
                print(f'{sequence}: {row_index+1}/{len(annotation_rows)} labeled frames', flush=True)
        sequence_results[sequence] = {
            'labeled_frames': len(seq_records),
            'visible_ground_truth': sum(bool(r['gt']) for r in seq_records),
            'metrics': score(seq_records, args.confidence),
        }
    archive.close()
    result = {
        'dataset': 'USC MCL drone dataset',
        'partition': 'Drone_test and Drone_test1; neither sequence extracted for training',
        'weights': str(args.weights.resolve()), 'confidence': args.confidence,
        'image_size': args.image_size, 'source_resolution': [1920,1080],
        'video_fps': 15, 'label_stride_frames': LABEL_STRIDE,
        'tiling': 'DroneDetector deployment tiling, mapped to original source coordinates',
        'labeled_frames': len(records), 'sequence_results': sequence_results,
        'metrics_all': score(records, args.confidence),
        'elapsed_seconds': round(time.perf_counter()-started, 2),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    print(f'Report: {output}', flush=True)


if __name__ == '__main__':
    main()
