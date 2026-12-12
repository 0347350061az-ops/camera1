"""Evaluate a YOLO detector and single-drone lock on video-disjoint DUT sequences."""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from drone_detection import DroneDetector, SingleDroneLock


DATA_ROOT = ROOT / 'data/datasets/dut-anti-uav/tracking'
DEFAULT_SPLIT = ROOT / 'data/datasets/dut_anti_uav_video_split_20261204/split_manifest.json'
DEFAULT_OUTPUT = ROOT / 'test_results/dut_tracking_video_split'
DISPLAY_FPS = 30.0  # source FPS is absent from this JPEG dataset
MOTION_BUCKETS = ('slow', 'medium', 'fast')


def motion_bucket(box_diagonals_per_source_frame):
    """Bucket target motion relative to its box size, normalized for sampling stride."""
    if box_diagonals_per_source_frame is None:
        return None
    if box_diagonals_per_source_frame <= 0.25:
        return 'slow'
    if box_diagonals_per_source_frame <= 1.0:
        return 'medium'
    return 'fast'


def summarize_motion_counts(counts):
    return {
        name: {
            'visible_moving_frames': int(values['frames']),
            'detection_recall_iou50': round(values['detected'] / max(1, values['frames']), 4),
            'tracked_recall_iou50': round(values['tracked'] / max(1, values['frames']), 4),
        }
        for name, values in (
            (name, counts.get(name, {'frames': 0, 'detected': 0, 'tracked': 0}))
            for name in MOTION_BUCKETS
        )
    }


def parse_box(line, width, height):
    x, y, box_width, box_height = map(float, line.split())
    if box_width <= 0 or box_height <= 0:
        return None
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(float(width), x + box_width), min(float(height), y + box_height)
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def category(box, width, height, image_size, tile_size):
    if not box:
        return None
    tile = min(max(height, width), tile_size or max(image_size, min(800, max(height, width))))
    model_side = max(box[2] - box[0], box[3] - box[1]) * image_size / tile
    if model_side <= 32:
        return 'small_le_32_model_px'
    if model_side <= 96:
        return 'medium_33_96_model_px'
    return 'large_gt_96_model_px'


def draw_overlay(frame, gt, raw, tracked, text):
    view = frame.copy()
    if gt:
        x1, y1, x2, y2 = map(int, gt)
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(view, 'GT', (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (0, 255, 0), 2, cv2.LINE_AA)
    for item in raw:
        x1, y1, x2, y2 = map(int, item['box'])
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(view, f"YOLO {item['score']:.2f}", (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 1, cv2.LINE_AA)
    if tracked:
        item = tracked[0]
        x1, y1, x2, y2 = map(int, item['box'])
        color = (255, 200, 0) if item.get('predicted') else (255, 0, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = 'REACQUIRED' if item.get('reacquired') else 'PREDICTED' if item.get('predicted') else 'LOCK'
        cv2.putText(view, label, (x1, min(view.shape[0] - 6, y2 + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
    cv2.putText(view, text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                .8, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-manifest', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--frames-root', type=Path, default=DATA_ROOT / 'Anti-UAV-Tracking-V0')
    parser.add_argument('--gt-root', type=Path, default=DATA_ROOT / 'Anti-UAV-Tracking-V0GT')
    parser.add_argument('--partition', choices=('val', 'test'), default='test')
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--confidence', type=float, default=.12,
                        help='matches camera.py default')
    parser.add_argument('--image-size', type=int, default=960)
    parser.add_argument('--tile-size', type=int, default=None)
    parser.add_argument('--tracker-max-misses', type=int, default=20,
                        help='SingleDroneLock frame retention after detections disappear')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--display-fps-assumption', type=float, default=DISPLAY_FPS,
                        help='normalization only; source sequence FPS is unspecified')
    args = parser.parse_args()
    if args.tracker_max_misses < 1:
        parser.error('--tracker-max-misses must be positive')
    split_data = json.loads(args.split_manifest.read_text(encoding='utf-8'))
    video_ids = split_data['split_by_video'][args.partition]
    source_frame_stride = max(1, int(split_data.get(f'{args.partition}_frame_stride', 1)))
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / 'overlays').mkdir(parents=True, exist_ok=True)
    model = DroneDetector(args.weights, args.confidence, args.image_size, args.tile_size)

    totals = defaultdict(lambda: {
        'tp': 0, 'fp': 0, 'fn': 0, 'tracked_tp': 0, 'tracked_fn': 0,
    })
    frame_rows = []
    miss_rows = []
    sequence_results = {}
    motion_counts_by_video = {}
    sample_paths = set()
    started = time.perf_counter()
    total_frames = 0
    total_fps = []
    for video_id in video_ids:
        sequence_dir = args.frames_root / video_id
        frames = sorted(sequence_dir.glob('*.jpg'))
        gt_path = args.gt_root / f'{video_id}_gt.txt'
        gt_lines = gt_path.read_text(encoding='utf-8-sig').splitlines()
        if len(frames) != len(gt_lines):
            raise ValueError(f'{video_id}: {len(frames)} frames vs {len(gt_lines)} GT rows')
        lock = SingleDroneLock(max_misses=args.tracker_max_misses)
        video_raw_fp = 0
        video_fp_visible_gt = 0
        video_fp_zero_box_gt = 0
        video_tracked_tp = 0
        video_tracked_fn = 0
        hidden_tracker_outputs = 0
        hidden_predicted_outputs = 0
        hidden_locked_detection_outputs = 0
        hidden_unconfirmed_outputs = 0
        visible_frames = 0
        video_start = time.perf_counter()
        hidden_runs = []
        current_hidden_start = None
        previous_gt_center = None
        previous_gt_box = None
        video_motion_counts = defaultdict(lambda: {'frames': 0, 'detected': 0, 'tracked': 0})
        movements = []
        per_video_rows = []
        sample_indices = {0, len(frames) // 2, len(frames) - 1}

        for index, (frame_path, gt_line) in enumerate(zip(frames, gt_lines)):
            tick = time.perf_counter()
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f'Could not read {frame_path}')
            height, width = image.shape[:2]
            gt_box = parse_box(gt_line, width, height)
            gt_motion_px_per_source_frame = None
            gt_motion_box_diagonals_per_source_frame = None
            gt_motion_bucket = None
            if index == 0 and gt_box:
                lock.select(gt_box, image)  # standard single-object tracking initialization
            raw = model.detect(image)
            detected_ms = model.last_ms
            timestamp = index / args.display_fps_assumption
            tracked = lock.update(raw, timestamp, image)
            elapsed_ms = (time.perf_counter() - tick) * 1000.
            total_fps.append(1000. / max(1e-9, elapsed_ms))
            total_frames += 1
            size_class = category(gt_box, width, height, args.image_size, args.tile_size)
            if gt_box:
                visible_frames += 1
                totals[size_class]['fn'] += 1
            else:
                previous_gt_center = None
                previous_gt_box = None
                if current_hidden_start is None:
                    current_hidden_start = index
            if gt_box and previous_gt_center is not None:
                center = ((gt_box[0] + gt_box[2]) / 2, (gt_box[1] + gt_box[3]) / 2)
                displacement = sum((center[j] - previous_gt_center[j]) ** 2
                                   for j in (0, 1)) ** .5
                movements.append((displacement, index, gt_box))
                gt_motion_px_per_source_frame = displacement / source_frame_stride
                current_diagonal = ((gt_box[2] - gt_box[0]) ** 2 +
                                    (gt_box[3] - gt_box[1]) ** 2) ** .5
                previous_diagonal = ((previous_gt_box[2] - previous_gt_box[0]) ** 2 +
                                     (previous_gt_box[3] - previous_gt_box[1]) ** 2) ** .5
                reference_diagonal = max(1., (current_diagonal + previous_diagonal) / 2)
                gt_motion_box_diagonals_per_source_frame = (
                    gt_motion_px_per_source_frame / reference_diagonal)
                gt_motion_bucket = motion_bucket(gt_motion_box_diagonals_per_source_frame)
            if gt_box:
                previous_gt_center = ((gt_box[0] + gt_box[2]) / 2,
                                      (gt_box[1] + gt_box[3]) / 2)
                previous_gt_box = gt_box
                if current_hidden_start is not None:
                    hidden_runs.append((current_hidden_start, index))
                    sample_indices.update({max(0, current_hidden_start - 1),
                                           current_hidden_start, max(0, index - 1), index})
                    current_hidden_start = None

            unmatched = list(range(len(raw)))
            matched_prediction = None
            if gt_box:
                best = max(unmatched, key=lambda idx: iou(gt_box, raw[idx]['box']),
                           default=None)
                if best is not None and iou(gt_box, raw[best]['box']) >= .5:
                    matched_prediction = best
                    unmatched.remove(best)
                    totals[size_class]['tp'] += 1
                    totals[size_class]['fn'] -= 1
                else:
                    miss_rows.append({'video': video_id, 'frame_index': index,
                                      'frame': str(frame_path), 'timestamp_30fps_s': timestamp,
                                      'size_class': size_class,
                                      'gt_xyxy': json.dumps([round(v, 2) for v in gt_box]),
                                      'best_prediction_iou': max((iou(gt_box, item['box'])
                                                                  for item in raw), default=0.),
                                      'best_prediction_score': max((item['score'] for item in raw),
                                                                   default=0.)})
            for raw_index in unmatched:
                totals['all']['fp'] += 1
                # Attribute unmatched detections to the visible target's size
                # bucket when one exists. Boxes in fully hidden/absent frames
                # remain in the overall FP total only.
                if gt_box:
                    totals[size_class]['fp'] += 1
                    video_fp_visible_gt += 1
                else:
                    video_fp_zero_box_gt += 1
                video_raw_fp += 1

            tracked_item = tracked[0] if tracked else None
            track_iou = iou(gt_box, tracked_item['box']) if gt_box and tracked_item else 0.
            if gt_box:
                totals[size_class]['tracked_fn'] += 1
                if track_iou >= .5:
                    totals[size_class]['tracked_tp'] += 1
                    totals[size_class]['tracked_fn'] -= 1
                    video_tracked_tp += 1
                else:
                    video_tracked_fn += 1
                if gt_motion_bucket:
                    counts = video_motion_counts[gt_motion_bucket]
                    counts['frames'] += 1
                    counts['detected'] += int(matched_prediction is not None)
                    counts['tracked'] += int(track_iou >= .5)
            elif tracked_item:
                hidden_tracker_outputs += 1
                if tracked_item.get('predicted'):
                    hidden_predicted_outputs += 1
                elif tracked_item.get('locked'):
                    hidden_locked_detection_outputs += 1
                else:
                    hidden_unconfirmed_outputs += 1
            row = {'video': video_id, 'frame_index': index,
                   'frame_number_1based': index + 1,
                   'display_timestamp_30fps_s': round(timestamp, 6),
                   'source_timestamp': 'unknown (JPEG sequence)',
                   'source_width': width, 'source_height': height,
                   'model_image_size': args.image_size, 'confidence_floor': args.confidence,
                   'detector_ms': round(detected_ms, 3), 'frame_pipeline_ms': round(elapsed_ms, 3),
                   'gt_visible': bool(gt_box), 'gt_size_class': size_class or '',
                   'gt_xyxy': json.dumps([round(v, 2) for v in gt_box]) if gt_box else '',
                   'gt_center_motion_px_per_source_frame': round(gt_motion_px_per_source_frame, 3)
                       if gt_motion_px_per_source_frame is not None else '',
                   'gt_motion_box_diagonals_per_source_frame': round(
                       gt_motion_box_diagonals_per_source_frame, 5)
                       if gt_motion_box_diagonals_per_source_frame is not None else '',
                   'gt_motion_speed_bucket': gt_motion_bucket or '',
                   'raw_predictions_xyxy_conf': json.dumps(
                       [{'box': [round(v, 2) for v in item['box']],
                         'confidence': round(item['score'], 6),
                         'track_id': item.get('track_id')} for item in raw],
                       separators=(',', ':')),
                   'matched_raw_iou': round(iou(gt_box, raw[matched_prediction]['box']), 4)
                       if matched_prediction is not None else 0.,
                   'tracked_xyxy': json.dumps([round(v, 2) for v in tracked_item['box']])
                       if tracked_item else '',
                   'tracked_predicted': bool(tracked_item.get('predicted')) if tracked_item else False,
                   'tracked_reacquired': bool(tracked_item.get('reacquired')) if tracked_item else False,
                   'tracked_iou': round(track_iou, 4)}
            frame_rows.append(row)
            per_video_rows.append(row)
            if gt_box and not matched_prediction:
                sample_indices.add(index)

            if index in sample_indices:
                sample_paths.add((video_id, index))

        if current_hidden_start is not None:
            hidden_runs.append((current_hidden_start, len(frames)))
            sample_indices.update({max(0, current_hidden_start - 1), current_hidden_start,
                                   len(frames) - 1})
        for _, index, _ in sorted(movements, reverse=True)[:3]:
            sample_indices.update({max(0, index - 1), index})
        # Re-read only requested frames to save overlays after selecting misses/fast motion.
        for index in sorted(sample_indices):
            frame_path = frames[index]
            image = cv2.imread(str(frame_path))
            height, width = image.shape[:2]
            gt_box = parse_box(gt_lines[index], width, height)
            # Find predictions/tracker records from the frame log.
            record = per_video_rows[index]
            raw = json.loads(record['raw_predictions_xyxy_conf'])
            raw = [{'box': item['box'], 'score': item['confidence']} for item in raw]
            tracked_box = json.loads(record['tracked_xyxy']) if record['tracked_xyxy'] else None
            tracked = [{'box': tracked_box, 'score': 0,
                        'predicted': record['tracked_predicted'],
                        'reacquired': record['tracked_reacquired']}] if tracked_box else []
            tag = ('miss' if gt_box and record['matched_raw_iou'] == 0 else
                   'hidden' if not gt_box else 'sample')
            text = f'{video_id} frame {index + 1} t={record["display_timestamp_30fps_s"]:.2f}s {tag}'
            output = args.output_root / 'overlays' / f'{video_id}_frame_{index + 1:05d}_{tag}.jpg'
            cv2.imwrite(str(output), draw_overlay(image, gt_box, raw, tracked, text))

        elapsed = time.perf_counter() - video_start
        reappearance_checks = []
        for run_index, (hidden_start, visible_again) in enumerate(hidden_runs):
            if visible_again >= len(per_video_rows):
                continue
            limit = min(len(per_video_rows), visible_again + 5)
            raw_delay = next((i - visible_again for i in range(visible_again, limit)
                              if per_video_rows[i]['matched_raw_iou'] >= .5), None)
            lock_delay = next((i - visible_again for i in range(visible_again, limit)
                               if per_video_rows[i]['tracked_iou'] >= .5), None)
            next_hidden_start = (hidden_runs[run_index + 1][0]
                                 if run_index + 1 < len(hidden_runs)
                                 else len(per_video_rows))
            raw_delay_any = next((i - visible_again
                                  for i in range(visible_again, next_hidden_start)
                                  if per_video_rows[i]['matched_raw_iou'] >= .5), None)
            lock_delay_any = next((i - visible_again
                                   for i in range(visible_again, next_hidden_start)
                                   if per_video_rows[i]['tracked_iou'] >= .5), None)
            reappearance_checks.append({'first_visible_frame_index': visible_again,
                                        'raw_reacquisition_delay_frames': raw_delay,
                                        'lock_reacquisition_delay_frames': lock_delay,
                                        'raw_reacquisition_delay_any_frames': raw_delay_any,
                                        'lock_reacquisition_delay_any_frames': lock_delay_any})
        raw_delays = [item['raw_reacquisition_delay_frames'] for item in reappearance_checks
                      if item['raw_reacquisition_delay_frames'] is not None]
        lock_delays = [item['lock_reacquisition_delay_frames'] for item in reappearance_checks
                       if item['lock_reacquisition_delay_frames'] is not None]
        raw_delays_any = [item['raw_reacquisition_delay_any_frames'] for item in reappearance_checks
                          if item['raw_reacquisition_delay_any_frames'] is not None]
        lock_delays_any = [item['lock_reacquisition_delay_any_frames'] for item in reappearance_checks
                           if item['lock_reacquisition_delay_any_frames'] is not None]
        sequence_results[video_id] = {
            'frames': len(frames), 'visible_frames': visible_frames,
            'hidden_or_absent_frames': len(frames) - visible_frames,
            'raw_false_positives': video_raw_fp,
            'false_positives_on_visible_gt_frames': video_fp_visible_gt,
            'false_positives_on_zero_box_gt_frames': video_fp_zero_box_gt,
            'false_positives_per_1000_frames': round(video_raw_fp * 1000 / max(1, len(frames)), 3),
            'false_positives_per_minute_at_30fps_playback': round(
                video_raw_fp * args.display_fps_assumption * 60 / max(1, len(frames)), 3),
            'processing_fps': round(len(frames) / max(elapsed, 1e-9), 3),
            'tracked_recall_iou50': round(video_tracked_tp / max(1, visible_frames), 4),
            'tracked_missed_visible_frames': video_tracked_fn,
            'hidden_tracker_output_frames': hidden_tracker_outputs,
            'hidden_predicted_hold_frames': hidden_predicted_outputs,
            'hidden_locked_detection_frames': hidden_locked_detection_outputs,
            'hidden_unconfirmed_candidate_frames': hidden_unconfirmed_outputs,
            'hidden_runs': hidden_runs,
            'occlusion_reappearances': len(reappearance_checks),
            'tracker_reacquisition_events': sum(
                bool(row.get('tracked_reacquired')) for row in per_video_rows),
            'raw_reacquired_within_5_frames': sum(
                item['raw_reacquisition_delay_frames'] is not None
                for item in reappearance_checks),
            'lock_reacquired_within_5_frames': sum(
                item['lock_reacquisition_delay_frames'] is not None
                for item in reappearance_checks),
            'raw_reacquired_eventually': len(raw_delays_any),
            'lock_reacquired_eventually': len(lock_delays_any),
            'mean_raw_reacquisition_delay_frames': round(
                sum(raw_delays) / len(raw_delays), 3) if raw_delays else None,
            'median_raw_reacquisition_delay_frames': median(raw_delays) if raw_delays else None,
            'mean_lock_reacquisition_delay_frames': round(
                sum(lock_delays) / len(lock_delays), 3) if lock_delays else None,
            'median_lock_reacquisition_delay_frames': median(lock_delays) if lock_delays else None,
            'mean_raw_reacquisition_delay_any_frames': round(
                sum(raw_delays_any) / len(raw_delays_any), 3) if raw_delays_any else None,
            'median_raw_reacquisition_delay_any_frames': median(raw_delays_any) if raw_delays_any else None,
            'mean_lock_reacquisition_delay_any_frames': round(
                sum(lock_delays_any) / len(lock_delays_any), 3) if lock_delays_any else None,
            'median_lock_reacquisition_delay_any_frames': median(lock_delays_any) if lock_delays_any else None,
            'reappearance_checks': reappearance_checks,
            'motion_recall_by_speed': summarize_motion_counts(video_motion_counts),
            'largest_gt_motion_px_per_sample': round(max((m[0] for m in movements), default=0.), 2),
            'largest_gt_motion_px_per_source_frame': round(
                max((m[0] for m in movements), default=0.) / source_frame_stride, 2),
        }
        motion_counts_by_video[video_id] = {
            name: dict(counts) for name, counts in video_motion_counts.items()
        }

    elapsed = time.perf_counter() - started
    total_gt = sum(v['tp'] + v['fn'] for key, v in totals.items() if key != 'all')
    category_metrics = {}
    for key, counts in totals.items():
        if key == 'all':
            continue
        denominator = counts['tp'] + counts['fn']
        category_metrics[key] = {
            **counts,
            'recall_iou50': round(counts['tp'] / max(1, denominator), 4),
            'tracked_recall_iou50': round(counts['tracked_tp'] / max(1, denominator), 4),
        }
    all_fp = totals['all']['fp']
    fp_on_visible_gt = sum(v['false_positives_on_visible_gt_frames'] for v in sequence_results.values())
    fp_on_zero_box_gt = sum(v['false_positives_on_zero_box_gt_frames'] for v in sequence_results.values())
    all_tracked_tp = sum(v['tracked_tp'] for key, v in totals.items() if key != 'all')
    all_tracked_fn = sum(v['tracked_fn'] for key, v in totals.items() if key != 'all')
    all_reappearances = [item for video in sequence_results.values()
                         for item in video['reappearance_checks']]
    raw_reacquired_5 = sum(item['raw_reacquisition_delay_frames'] is not None
                           for item in all_reappearances)
    lock_reacquired_5 = sum(item['lock_reacquisition_delay_frames'] is not None
                            for item in all_reappearances)
    raw_reacquired_any = sum(item['raw_reacquisition_delay_any_frames'] is not None
                             for item in all_reappearances)
    lock_reacquired_any = sum(item['lock_reacquisition_delay_any_frames'] is not None
                              for item in all_reappearances)
    total_duration_minutes = total_frames / args.display_fps_assumption / 60.
    all_motion_counts = defaultdict(lambda: {'frames': 0, 'detected': 0, 'tracked': 0})
    for video_counts in motion_counts_by_video.values():
        for name, counts in video_counts.items():
            for key in ('frames', 'detected', 'tracked'):
                all_motion_counts[name][key] += counts[key]
    result = {
        'partition': args.partition, 'videos': video_ids, 'weights': str(args.weights),
        'image_size': args.image_size, 'confidence': args.confidence,
        'tracker': {'name': 'SingleDroneLock', 'max_misses': args.tracker_max_misses},
        'tile_size': args.tile_size or 'DroneDetector default (up to 800px, 15% overlap)',
        'coordinate_space': 'Original frame pixels; Detector returns tile offsets to source coordinates.',
        'source_fps': 'unknown for image sequences',
        'false_positive_rate_note': f'Per-minute values use {args.display_fps_assumption} fps display convention; compare per 1000 frames as the source FPS is unspecified.',
        'zero_box_annotation_note': 'The source GT uses a zero/negative box sentinel for not-visible frames. Training-split visual review found some edge-visible drone frames with this sentinel; false positives are reported separately for visible-GT and zero-box-GT frames. Test frames have not been manually reviewed.',
        'frames': total_frames, 'visible_gt_frames': total_gt,
        'false_positives': all_fp,
        'false_positives_on_visible_gt_frames': fp_on_visible_gt,
        'false_positives_on_zero_box_gt_frames': fp_on_zero_box_gt,
        'false_positives_per_1000_frames': round(all_fp * 1000 / max(1, total_frames), 3),
        'false_positives_per_minute_at_display_fps': round(all_fp / max(1e-9, total_duration_minutes), 3),
        'detection_recall_by_model_space_box_size_iou50': category_metrics,
        'motion_speed_definition': {
            'normalization': 'GT center displacement divided by annotated source-frame stride and mean box diagonal',
            'source_frame_stride': source_frame_stride,
            'slow': '<=0.25 box diagonals per source frame',
            'medium': '>0.25 and <=1.0 box diagonals per source frame',
            'fast': '>1.0 box diagonal per source frame',
            'note': 'Source video FPS is unavailable; these are per-frame motion buckets, not physical speed.',
        },
        'motion_recall_by_speed': summarize_motion_counts(all_motion_counts),
        'tracked_recall_iou50': round(all_tracked_tp / max(1, total_gt), 4),
        'tracked_missed_visible_frames': all_tracked_fn,
        'occlusion_reappearances': len(all_reappearances),
        'raw_reacquired_within_5_frames': raw_reacquired_5,
        'lock_reacquired_within_5_frames': lock_reacquired_5,
        'raw_reacquired_eventually': raw_reacquired_any,
        'lock_reacquired_eventually': lock_reacquired_any,
        'hidden_tracker_output_frames': sum(v['hidden_tracker_output_frames'] for v in sequence_results.values()),
        'hidden_predicted_hold_frames': sum(v['hidden_predicted_hold_frames'] for v in sequence_results.values()),
        'hidden_locked_detection_frames': sum(v['hidden_locked_detection_frames'] for v in sequence_results.values()),
        'hidden_unconfirmed_candidate_frames': sum(v['hidden_unconfirmed_candidate_frames'] for v in sequence_results.values()),
        'missed_visible_frames': len(miss_rows),
        'misses_csv': str(args.output_root / 'missed_frames.csv'),
        'per_frame_csv': str(args.output_root / 'per_frame.csv'),
        'overlay_dir': str(args.output_root / 'overlays'),
        'processing_fps_over_frames': round(total_frames / max(elapsed, 1e-9), 3),
        'mean_frame_pipeline_fps': round(sum(total_fps) / max(1, len(total_fps)), 3),
        'elapsed_seconds': round(elapsed, 2), 'per_video': sequence_results,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    if frame_rows:
        with (args.output_root / 'per_frame.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(frame_rows[0]))
            writer.writeheader()
            writer.writerows(frame_rows)
    if miss_rows:
        with (args.output_root / 'missed_frames.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(miss_rows[0]))
            writer.writeheader()
            writer.writerows(miss_rows)
    (args.output_root / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
