"""Evaluate the tiled drone detector on a DUT Anti-UAV detection split."""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from drone_detection import DroneDetector


def read_ground_truth(xml_path):
    annotation = ET.parse(xml_path).getroot()
    boxes = []
    for obj in annotation.findall('object'):
        item = obj.find('bndbox')
        if item is not None:
            boxes.append([float(item.findtext('xmin')), float(item.findtext('ymin')),
                          float(item.findtext('xmax')), float(item.findtext('ymax'))])
    return boxes


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    area_a = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
    area_b = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
    return inter / max(1e-9, area_a+area_b-inter)


def measure(records, threshold):
    tp = fp = fn = 0
    overlaps = []
    for _, gt, predictions in records:
        used = set()
        candidates = sorted((p for p in predictions if p['score'] >= threshold),
                            key=lambda p: p['score'], reverse=True)
        for prediction in candidates:
            matches = sorted(((iou(prediction['box'], box), index)
                              for index, box in enumerate(gt) if index not in used), reverse=True)
            if matches and matches[0][0] >= .5:
                tp += 1
                used.add(matches[0][1])
                overlaps.append(matches[0][0])
            else:
                fp += 1
        fn += len(gt)-len(used)
    precision = tp / max(1, tp+fp)
    recall = tp / max(1, tp+fn)
    return {'confidence': threshold, 'TP': tp, 'FP': fp, 'FN': fn,
            'precision': round(precision, 4), 'recall': round(recall, 4),
            'F1': round(2*precision*recall/max(1e-9, precision+recall), 4),
            'mean_IoU_TP': round(sum(overlaps)/max(1, len(overlaps)), 4)}


def average_precision(records):
    gt_count = sum(len(record[1]) for record in records)
    predictions = sorted(((p['score'], image_index, p['box'])
                          for image_index, (_, _, items) in enumerate(records)
                          for p in items), reverse=True)
    matched = defaultdict(set)
    true_positives, false_positives = [], []
    tp = fp = 0
    for _, image_index, box in predictions:
        gt = records[image_index][1]
        matches = sorted(((iou(box, target), index)
                          for index, target in enumerate(gt)
                          if index not in matched[image_index]), reverse=True)
        if matches and matches[0][0] >= .5:
            tp += 1
            matched[image_index].add(matches[0][1])
        else:
            fp += 1
        true_positives.append(tp)
        false_positives.append(fp)
    recalls = [value/max(1, gt_count) for value in true_positives]
    precisions = [t/max(1, t+f) for t, f in zip(true_positives, false_positives)]
    return sum(max((p for p, r in zip(precisions, recalls) if r >= level), default=0.)
               for level in (i/100 for i in range(101))) / 101


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--weights', type=Path, default=ROOT/'data/models/yolov11s-drone-detector-dut.pt')
    parser.add_argument('--confidence-floor', type=float, default=.05)
    parser.add_argument('--image-size', type=int, default=640)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    split = ROOT / 'data/datasets/dut-anti-uav/detection' / args.split
    images = sorted((split/'img').glob('*.jpg'))
    if not images:
        raise FileNotFoundError(f'No images in {split}/img')
    detector = DroneDetector(args.weights, args.confidence_floor, args.image_size)
    records = []
    started = time.perf_counter()
    for number, image_path in enumerate(images, 1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f'Cannot read {image_path}')
        gt = read_ground_truth(split/'xml'/f'{image_path.stem}.xml')
        predictions = detector.detect(frame)
        records.append((image_path.name, gt,
                        [{'box': p['box'], 'score': p['score']} for p in predictions]))
        if number % 500 == 0:
            print(f'{args.weights.name}: {number}/{len(images)} images', flush=True)
    result = {'split': args.split, 'weights': str(args.weights), 'images': len(records),
              'ground_truth_boxes': sum(len(record[1]) for record in records),
              'IoU_threshold': .5,
              'AP50_confidence_floor': round(average_precision(records), 4),
              'threshold_metrics': [measure(records, threshold)
                                   for threshold in (.25, .5, .7)],
              'elapsed_seconds': round(time.perf_counter()-started, 2)}
    output = args.output or ROOT/'test_results'/f'dut_anti_uav_{args.split}_{args.weights.stem}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    print(f'Report: {output}', flush=True)


if __name__ == '__main__':
    main()
