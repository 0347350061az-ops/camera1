"""Preserve reviewed difficult frames from the user's 10.mp4 as train data.

Boxes are in original 640x512 frame coordinates. Frames with uncertain target
visibility are intentionally not exported; frame 148 is an audited full
occlusion and receives an empty label.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'video drone/thuong/10.mp4'
DEFAULT_OUTPUT = ROOT / 'data/datasets/user_camera_hardcase_20261207_v2'

# (0-based source frame, xyxy in original source pixels, review note)
ANNOTATIONS = [
    (112, (460, 290, 486, 306), 'drone visible against tree branches'),
    (120, (457, 316, 484, 331), 'drone partially occluded by tree'),
    (124, (457, 316, 482, 330), 'drone partially occluded by tree'),
    (136, (452, 333, 481, 350), 'drone partially occluded by tree'),
    (148, None, 'drone fully hidden by tree; empty label'),
    (232, (413.384, 332.862, 443.362, 355.773), 'clear tree-line reappearance box visually reviewed'),
    (240, (414.489, 328.441, 439.817, 348.706), 'clear model box visually reviewed'),
    (250, (414.803, 317.535, 439.225, 337.066), 'clear model box visually reviewed'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output: {output}')
    (output / 'images/train').mkdir(parents=True, exist_ok=True)
    (output / 'labels/train').mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open source video: {source}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if (width, height) != (640, 512):
        raise ValueError(f'Expected reviewed source geometry 640x512, got {width}x{height}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    review_tiles, records = [], []
    for frame_index, box, note in ANNOTATIONS:
        if frame_index >= declared:
            raise ValueError(f'Frame {frame_index} outside source ({declared} frames)')
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame.shape[1] != width or frame.shape[0] != height:
            raise RuntimeError(f'Failed to read source frame {frame_index}')
        stem = f'thuong10_f{frame_index:06d}'
        image_path = output / 'images/train' / f'{stem}.jpg'
        label_path = output / 'labels/train' / f'{stem}.txt'
        if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 98]):
            raise RuntimeError(f'Could not write {image_path}')
        rows = []
        if box is not None:
            x1, y1, x2, y2 = map(float, box)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f'Invalid box for frame {frame_index}: {box}')
            xc, yc = (x1+x2)/(2*width), (y1+y2)/(2*height)
            bw, bh = (x2-x1)/width, (y2-y1)/height
            rows.append(f'0 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}')
            x1i, y1i, x2i, y2i = map(int, (x1, y1, x2, y2))
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)
            crop = overlay[max(0,y1i-25):min(height,y2i+25),
                           max(0,x1i-25):min(width,x2i+25)]
            crop = cv2.resize(crop, (360, 300), interpolation=cv2.INTER_CUBIC)
        else:
            crop = cv2.resize(frame, (360, 288), interpolation=cv2.INTER_AREA)
            cv2.putText(crop, 'FULL OCCLUSION / EMPTY LABEL', (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1, cv2.LINE_AA)
        label_path.write_text('\n'.join(rows), encoding='utf-8')
        cv2.putText(crop, f'frame {frame_index}  {frame_index/fps:.2f}s', (8, crop.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        review_tiles.append(crop)
        records.append({
            'frame_index_0based': frame_index, 'timestamp_sec': round(frame_index/fps, 6),
            'source_video': str(source), 'source_sha256': digest,
            'source_width': width, 'source_height': height, 'source_fps': fps,
            'label_xyxy_original_pixels': list(box) if box is not None else None,
            'visible_target': box is not None, 'review_note': note,
            'image': str(image_path), 'label': str(label_path),
        })
    cap.release()
    preview = np.zeros((len(review_tiles)//2 * 320, 720, 3), dtype=np.uint8)
    for index, tile in enumerate(review_tiles):
        x, y = (index % 2) * 360, (index // 2) * 320
        preview[y:y+tile.shape[0], x:x+360] = tile
    preview_path = ROOT / 'runs/video_trials/tree_hardcase_labels_preview.jpg'
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with (output / 'annotation_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    report = {
        'source_video': str(source), 'source_sha256': digest,
        'source_frames': declared, 'source_fps': fps,
        'source_resolution': [width, height],
        'label_class': 'drone (class 0)', 'labels_in_original_frame_coordinates': True,
        'selected_frames': len(records),
        'positive_frames': sum(row['visible_target'] for row in records),
        'full_occlusion_empty_frames': sum(not row['visible_target'] for row in records),
        'uncertain_frames_excluded': True,
        'annotations': records, 'annotation_preview': str(preview_path),
    }
    (output / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
