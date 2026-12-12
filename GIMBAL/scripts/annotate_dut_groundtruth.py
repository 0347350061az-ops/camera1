"""Write visual copies of DUT images with their ground-truth drone boxes drawn."""
import argparse
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data/datasets'
TRACK_FRAMES = DATA_ROOT / 'dut-anti-uav/tracking/Anti-UAV-Tracking-V0'
TRACK_GT = DATA_ROOT / 'dut-anti-uav/tracking/Anti-UAV-Tracking-V0GT'
YOLO_ROOT = DATA_ROOT / 'dut_anti_uav_yolo'
OUTPUT_ROOT = ROOT / 'runs/dataset_previews/dut_gt_images'


def draw_box(image, box, color=(0, 255, 0)):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, min(w - 1, int(round(x1)))), max(0, min(w - 1, int(round(x2))))
    y1, y2 = max(0, min(h - 1, int(round(y1)))), max(0, min(h - 1, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(image, (x1, y1), (x2, y2), color, max(2, round(min(h, w) / 450)))
    cv2.putText(image, 'drone GT', (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                max(.55, min(h, w) / 1400), color, 2, cv2.LINE_AA)


def paint_tracking(frames_root, annotations_root, output_root):
    count = visible = 0
    for sequence in sorted(path for path in frames_root.iterdir() if path.is_dir()):
        gt_path = annotations_root / f'{sequence.name}_gt.txt'
        frames = sorted(sequence.glob('*.jpg'))
        lines = gt_path.read_text(encoding='utf-8-sig').splitlines()
        if len(frames) != len(lines):
            raise ValueError(f'{sequence.name}: {len(frames)} frames but {len(lines)} labels')
        destination = output_root / 'tracking' / sequence.name
        destination.mkdir(parents=True, exist_ok=True)
        for frame_path, line in zip(frames, lines):
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f'Could not read {frame_path}')
            vals = line.replace(',', ' ').split()
            if len(vals) != 4:
                raise ValueError(f'Invalid tracking label in {gt_path}: {line!r}')
            x, y, width, height = map(float, vals)
            if width > 0 and height > 0:
                draw_box(image, (x, y, x + width, y + height))
                visible += 1
            output = destination / frame_path.name
            if not cv2.imwrite(str(output), image):
                raise RuntimeError(f'Could not write {output}')
            count += 1
        print(f'{sequence.name}: wrote {len(frames)} annotated copies', flush=True)
    return count, visible


def paint_yolo(images_root, labels_root, output_root, split):
    count = visible = 0
    for image_path in sorted(path for path in images_root.iterdir() if path.is_file()):
        if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        label_path = labels_root / f'{image_path.stem}.txt'
        if not label_path.is_file():
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f'Could not read {image_path}')
        h, w = image.shape[:2]
        rows = [row.split() for row in label_path.read_text(encoding='utf-8').splitlines()
                if row.strip()]
        for row in rows:
            if len(row) != 5:
                raise ValueError(f'Invalid YOLO label in {label_path}: {row!r}')
            _, xc, yc, bw, bh = map(float, row)
            box = ((xc - bw / 2) * w, (yc - bh / 2) * h,
                   (xc + bw / 2) * w, (yc + bh / 2) * h)
            draw_box(image, box)
            visible += 1
        destination = output_root / 'detection' / split / image_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), image):
            raise RuntimeError(f'Could not write {destination}')
        count += 1
    return count, visible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-frames', type=Path, default=TRACK_FRAMES)
    parser.add_argument('--tracking-labels', type=Path, default=TRACK_GT)
    parser.add_argument('--yolo-root', type=Path, default=YOLO_ROOT)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    tracking_count, tracking_visible = paint_tracking(
        args.tracking_frames, args.tracking_labels, args.output_root)
    print(f'Tracking overlays: {tracking_count} frames, {tracking_visible} visible boxes',
          flush=True)
    for split in ('train', 'val'):
        images = args.yolo_root / 'images' / split
        labels = args.yolo_root / 'labels' / split
        count, boxes = paint_yolo(images, labels, args.output_root, split)
        print(f'Detection {split}: {count} images, {boxes} boxes', flush=True)
    print(f'Annotated copies: {args.output_root}')


if __name__ == '__main__':
    main()
