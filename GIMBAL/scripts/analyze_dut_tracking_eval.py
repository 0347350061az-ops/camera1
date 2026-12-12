"""Summarize detection and SingleDroneLock results from evaluator CSV files."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    area_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    area_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root', type=Path, required=True)
    args = parser.parse_args()
    with (args.result_root / 'per_frame.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))

    size_counts = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    per_video = defaultdict(list)
    fp_total = tp_total = fn_total = 0
    for row in rows:
        per_video[row['video']].append(row)
        predictions = json.loads(row['raw_predictions_xyxy_conf'])
        gt_visible = row['gt_visible'] == 'True'
        gt = json.loads(row['gt_xyxy']) if gt_visible and row['gt_xyxy'] else None
        cls = row['gt_size_class'] if gt_visible else None
        matched = None
        if gt:
            overlaps = [iou(gt, item['box']) for item in predictions]
            if overlaps and max(overlaps) >= .5:
                matched = max(range(len(overlaps)), key=overlaps.__getitem__)
                size_counts[cls]['tp'] += 1
                tp_total += 1
            else:
                size_counts[cls]['fn'] += 1
                fn_total += 1
        frame_fp = len(predictions) - (1 if matched is not None else 0)
        fp_total += frame_fp
        if cls:
            size_counts[cls]['fp'] += frame_fp

    lock = defaultdict(lambda: {
        'visible_frames': 0, 'correct_iou50_frames': 0,
        'wrong_or_lost_visible_frames': 0, 'stale_prediction_wrong_frames': 0,
        'wrong_measured_box_frames': 0, 'no_output_visible_frames': 0,
        'wrong_lock_episodes': 0, 'hidden_frames_with_tracker_output': 0,
    })
    for video, video_rows in per_video.items():
        previous_bad = False
        previous_index = None
        for row in video_rows:
            stats = lock[video]
            index = int(row['frame_index'])
            if row['gt_visible'] != 'True':
                if row['tracked_xyxy']:
                    stats['hidden_frames_with_tracker_output'] += 1
                previous_bad = False
                previous_index = index
                continue
            stats['visible_frames'] += 1
            is_bad = float(row['tracked_iou'] or 0.) < .5
            if is_bad:
                stats['wrong_or_lost_visible_frames'] += 1
                if row['tracked_predicted'] == 'True':
                    stats['stale_prediction_wrong_frames'] += 1
                elif row['tracked_xyxy']:
                    stats['wrong_measured_box_frames'] += 1
                else:
                    stats['no_output_visible_frames'] += 1
                if not previous_bad or previous_index is None or index != previous_index + 1:
                    stats['wrong_lock_episodes'] += 1
            else:
                stats['correct_iou50_frames'] += 1
            previous_bad = is_bad
            previous_index = index

    result = {
        'definition': {
            'detection_match': 'best IoU >= 0.50',
            'lock_correct': 'SingleDroneLock box IoU >= 0.50 on visible GT frames',
            'wrong_lock_episode': 'consecutive visible GT frames with lock IoU < 0.50; hidden frames split episodes',
            'fp_count': 'all unmatched detector boxes, including frames whose GT says drone is absent/hidden',
            'source_fps': 'unknown; FPs/minute use the evaluator 30 FPS display convention',
        },
        'detection_by_size': {
            key: {**value, 'recall_iou50': round(value['tp'] / max(1, value['tp'] + value['fn']), 4)}
            for key, value in size_counts.items()
        },
        'detection_totals': {
            'visible_gt_frames': tp_total + fn_total, 'tp_frames': tp_total,
            'missed_visible_frames': fn_total, 'unmatched_prediction_boxes': fp_total,
            'recall_iou50': round(tp_total / max(1, tp_total + fn_total), 4),
            'false_positives_per_1000_frames': round(fp_total * 1000 / max(1, len(rows)), 3),
            'false_positives_per_minute_at_30fps': round(fp_total * 30 * 60 / max(1, len(rows)), 3),
        },
        'single_drone_lock_by_video': {
            video: {
                **counts,
                'correct_iou50_rate': round(counts['correct_iou50_frames'] /
                                            max(1, counts['visible_frames']), 4),
            }
            for video, counts in lock.items()
        },
    }
    out = args.result_root / 'diagnostics.json'
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
