"""Build a video-disjoint DUT Anti-UAV detection/tracking YOLO dataset."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/datasets'
TRACK_ROOT = DATA / 'dut-anti-uav/tracking'
TRACK_FRAMES = TRACK_ROOT / 'Anti-UAV-Tracking-V0'
TRACK_GT = TRACK_ROOT / 'Anti-UAV-Tracking-V0GT'
DETECT = DATA / 'dut-anti-uav/detection'
YOLO_SOURCE = DATA / 'dut_anti_uav_yolo'
KAGGLE_SOURCE = DATA / 'drone-dataset-uav/dataset_xml_format'
DEFAULT_OUTPUT = DATA / 'dut_anti_uav_video_split_20261204'
SYNC_OUTPUT = ROOT / 'runs/dataset_previews/dut_video_split_sync'

# Chosen by video group, with test coverage for tiny targets and long occlusions.
SPLITS = {
    'train': {'video01', 'video02', 'video03', 'video05', 'video06', 'video08',
              'video11', 'video13', 'video14', 'video16', 'video17', 'video20'},
    'val': {'video04', 'video10', 'video12', 'video18'},
    'test': {'video07', 'video09', 'video15', 'video19'},
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def read_gt(line, width, height):
    values = list(map(int, line.split()))
    if len(values) != 4:
        raise ValueError(f'Expected four integers in GT row: {line!r}')
    x, y, box_width, box_height = values
    # DUT marks a fully absent/occluded drone with four -100 values.
    if box_width <= 0 or box_height <= 0:
        return None, values
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + box_width), min(height, y + box_height)
    if x2 <= x1 or y2 <= y1:
        return None, values
    return (float(x1), float(y1), float(x2), float(y2)), values


def yolo_label(box, width, height):
    x1, y1, x2, y2 = box
    xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
    bw, bh = (x2 - x1) / width, (y2 - y1) / height
    reconstructed = ((xc - bw / 2) * width, (yc - bh / 2) * height,
                     (xc + bw / 2) * width, (yc + bh / 2) * height)
    if max(abs(a - b) for a, b in zip(box, reconstructed)) > .01:
        raise ValueError(f'YOLO coordinate round-trip failed for {box}')
    return f'0 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}'


def paint_sync_sample(frame, box, label, output):
    if box:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, f'{label} | drone absent/occluded', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f'Could not write sync sample {output}')


def add_image_and_label(source_image, source_label, out_root, split, name, source_name,
                        image_rows):
    image = cv2.imread(str(source_image))
    if image is None:
        raise RuntimeError(f'Could not read {source_image}')
    height, width = image.shape[:2]
    raw_label = source_label.read_text(encoding='utf-8').splitlines()
    rows = [row.strip() for row in raw_label if row.strip()]
    for row in rows:
        vals = row.split()
        if len(vals) != 5 or int(float(vals[0])) != 0:
            raise ValueError(f'Expected class 0 / drone YOLO label in {source_label}: {row!r}')
        _, xc, yc, bw, bh = map(float, vals)
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f'Out-of-range YOLO label in {source_label}: {row!r}')
    target = out_root / 'images' / split / name
    link_or_copy(source_image, target)
    target_label = out_root / 'labels' / split / f'{Path(name).stem}.txt'
    target_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_label, target_label)
    image_rows.append({'split': split, 'source': source_name, 'image': str(source_image),
                       'frame_index_1based': '', 'width': width, 'height': height,
                       'visible': bool(rows), 'boxes': len(rows), 'sha256': sha256(source_image)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--sync-output', type=Path, default=SYNC_OUTPUT)
    parser.add_argument('--train-stride', type=int, default=10)
    parser.add_argument('--val-stride', type=int, default=5)
    args = parser.parse_args()
    if args.train_stride < 1 or args.val_stride < 1:
        parser.error('strides must be positive')
    if args.output_root.exists():
        raise FileExistsError(f'Refusing to overwrite split dataset: {args.output_root}')

    out = args.output_root.resolve()
    for split in ('train', 'val', 'test'):
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
    image_rows, frame_rows, sequence_rows = [], [], []
    for split in ('train', 'val'):
        source_split = 'train' if split == 'train' else 'val'
        img_root = DETECT / source_split / 'img'
        label_root = YOLO_SOURCE / 'labels' / source_split
        for source_image in sorted(img_root.glob('*.jpg')):
            source_label = label_root / f'{source_image.stem}.txt'
            add_image_and_label(source_image, source_label, out, split,
                                f'dut_{source_split}_{source_image.name}',
                                f'dut_detection_{source_split}', image_rows)

    for source_image in sorted((YOLO_SOURCE / 'images/train').glob('kaggle_*')):
        source_label = YOLO_SOURCE / 'labels/train' / f'{source_image.stem}.txt'
        add_image_and_label(source_image, source_label, out, 'train', source_image.name,
                            'kaggle_uav', image_rows)

    track_dirs = sorted(path for path in TRACK_FRAMES.iterdir() if path.is_dir())
    if set(SPLITS['train'] | SPLITS['val'] | SPLITS['test']) != {p.name for p in track_dirs}:
        raise ValueError('Video split lists do not cover the tracking sequence directories exactly')

    for sequence in track_dirs:
        split = next(key for key, names in SPLITS.items() if sequence.name in names)
        gt_path = TRACK_GT / f'{sequence.name}_gt.txt'
        gt_lines = gt_path.read_text(encoding='utf-8-sig').splitlines()
        frames = sorted(sequence.glob('*.jpg'))
        expected_names = [f'{i:05d}.jpg' for i in range(1, len(frames) + 1)]
        if [frame.name for frame in frames] != expected_names:
            raise ValueError(f'{sequence.name}: frame names must be continuous and 1-based')
        if len(frames) != len(gt_lines):
            raise ValueError(f'{sequence.name}: {len(frames)} frames vs {len(gt_lines)} GT rows')
        sidecar = sequence / f'{sequence.name}_gt_first.txt'
        if sidecar.is_file() and sidecar.read_text(encoding='utf-8-sig').splitlines()[0].split() != gt_lines[0].split():
            raise ValueError(f'{sequence.name}: first-frame sidecar disagrees with GT row 1')

        selected = set()
        stride = args.train_stride if split == 'train' else args.val_stride
        for i in range(0, len(frames), stride if split != 'test' else 1):
            selected.add(i)
        # Inspect the first, middle, last and both sides of visibility transitions.
        selected_for_overlay = {0, len(frames) // 2, len(frames) - 1}
        visible_flags = []
        seq_sizes = set()
        visible_count = hidden_count = clipped_count = 0
        for i, (frame_path, line) in enumerate(zip(frames, gt_lines)):
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f'Could not read {frame_path}')
            height, width = image.shape[:2]
            seq_sizes.add((width, height))
            box, raw_box = read_gt(line, width, height)
            is_visible = box is not None
            visible_flags.append(is_visible)
            digest = sha256(frame_path)
            if is_visible:
                visible_count += 1
                if (raw_box[0] < 0 or raw_box[1] < 0 or
                        raw_box[0] + raw_box[2] > width or
                        raw_box[1] + raw_box[3] > height):
                    clipped_count += 1
                yolo_row = yolo_label(box, width, height)
            else:
                hidden_count += 1
                yolo_row = ''

            if i in selected:
                if split == 'test':
                    name = f'{sequence.name}/{frame_path.name}'
                else:
                    name = f'track_{sequence.name}_{frame_path.name}'
                target = out / 'images' / split / name
                link_or_copy(frame_path, target)
                label_path = (out / 'labels' / split / Path(name)).with_suffix('.txt')
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.write_text(yolo_row, encoding='utf-8')
                image_rows.append({'split': split, 'source': f'dut_tracking_{sequence.name}',
                                   'image': str(frame_path), 'frame_index_1based': i + 1,
                                   'width': width, 'height': height, 'visible': is_visible,
                                   'boxes': int(is_visible), 'sha256': digest})

            # Full frame-manifest records also cover source frames not sampled for train/val.
            frame_rows.append({'video': sequence.name, 'split': split,
                               'image': str(frame_path),
                               'frame_index_1based': i + 1,
                               'filename': frame_path.name, 'width': width, 'height': height,
                               'source_fps': 'unknown', 'visible': int(is_visible),
                               'gt_x': raw_box[0], 'gt_y': raw_box[1],
                               'gt_width': raw_box[2], 'gt_height': raw_box[3],
                               'used_for_yolo': int(i in selected), 'sha256': digest})
            if i in selected_for_overlay:
                overlay = image.copy()
                position = 'start' if i == 0 else 'middle' if i == len(frames)//2 else 'end'
                paint_sync_sample(overlay, box,
                                  f'{sequence.name} frame {i + 1} ({position})',
                                  args.sync_output / f'{sequence.name}_{position}_f{i + 1:05d}.jpg')

        for i in range(1, len(visible_flags)):
            if visible_flags[i] != visible_flags[i - 1]:
                selected_for_overlay.update((i - 1, i))
        # Also save the transition samples after detecting visibility boundaries.
        for i in selected_for_overlay - {0, len(frames)//2, len(frames)-1}:
            frame_path = frames[i]
            image = cv2.imread(str(frame_path))
            height, width = image.shape[:2]
            box, _ = read_gt(gt_lines[i], width, height)
            paint_sync_sample(image, box,
                              f'{sequence.name} frame {i + 1} (visibility transition)',
                              args.sync_output / f'{sequence.name}_transition_f{i + 1:05d}.jpg')

        sequence_rows.append({'video': sequence.name, 'split': split,
                              'frames': len(frames), 'gt_lines': len(gt_lines),
                              'frame_indexing': '1-based; 00001.jpg matches GT line 1',
                              'frame_sizes': sorted([list(size) for size in seq_sizes]),
                              'source_fps': None, 'preview_fps': 10,
                              'visible_boxes': visible_count, 'hidden_or_absent': hidden_count,
                              'out_of_frame_boxes_clipped': clipped_count,
                              'train_val_stride': stride if split != 'test' else 1,
                              'sidecar_first_box_checked': sidecar.is_file()})

    # Exact byte hashes catch duplicate frames/images across train/val/test.
    seen_hashes = {}
    cross_split_duplicates = []
    for row in image_rows:
        digest, split = row['sha256'], row['split']
        if digest in seen_hashes and seen_hashes[digest]['split'] != split:
            cross_split_duplicates.append({'sha256': digest,
                                           'first': seen_hashes[digest]['image'],
                                           'duplicate': row['image'],
                                           'first_split': seen_hashes[digest]['split'],
                                           'duplicate_split': split})
        else:
            seen_hashes.setdefault(digest, {'split': split, 'image': row['image']})

    with (out / 'image_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)
    with (out / 'tracking_frame_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)
    split_data = {'class_names': {0: 'drone'}, 'fps_source': None,
                  'fps_note': 'JPEG sequence source does not specify original FPS; 10 FPS is preview playback only.',
                  'color': 'Stored images are unmodified JPEG; OpenCV reads BGR and Ultralytics loader converts for model input.',
                  'resize': 'No offline resize or crop. YOLO letterboxes full original frame to imgsz=960.',
                  'inference': 'DroneDetector uses 800px overlapping tiles at imgsz=960; adds tile offsets back to original frame coordinates.',
                  'train_frame_stride': args.train_stride, 'val_frame_stride': args.val_stride,
                  'test_frame_stride': 1, 'split_by_video': {k: sorted(v) for k, v in SPLITS.items()},
                  'sequences': sequence_rows, 'cross_split_exact_duplicates': cross_split_duplicates,
                  'frame_count_by_split': {k: sum(r['frames'] for r in sequence_rows if r['split'] == k)
                                           for k in SPLITS}}
    (out / 'split_manifest.json').write_text(json.dumps(split_data, indent=2), encoding='utf-8')
    (out / 'dataset.yaml').write_text(
        f'path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
        'names:\n  0: drone\n', encoding='utf-8')
    if cross_split_duplicates:
        raise RuntimeError(f'Found exact duplicate image content across splits: {cross_split_duplicates[:5]}')
    print(json.dumps({'output': str(out), 'images': len(image_rows),
                      'tracking_frames': len(frame_rows), 'sequences': sequence_rows,
                      'cross_split_exact_duplicates': cross_split_duplicates}, indent=2))


if __name__ == '__main__':
    main()
