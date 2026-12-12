"""Convert DUT Anti-UAV tracking annotations into YOLO labels and GT previews."""
import argparse
import os
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
TRACKING_ROOT = ROOT / 'data/datasets/dut-anti-uav/tracking'
DEFAULT_FRAMES = TRACKING_ROOT / 'Anti-UAV-Tracking-V0'
DEFAULT_ANNOTATIONS = TRACKING_ROOT / 'Anti-UAV-Tracking-V0GT'
DEFAULT_OUTPUT = ROOT / 'data/datasets/dut_anti_uav_tracking_yolo'
DEFAULT_PREVIEWS = ROOT / 'runs/dataset_previews/dut_tracking_gt'


def read_box(line, width, height):
    values = line.replace(',', ' ').split()
    if len(values) != 4:
        raise ValueError(f'Expected x y w h, got: {line!r}')
    x, y, box_width, box_height = map(float, values)
    if box_width <= 0 or box_height <= 0:
        return None
    x1 = max(0., min(width, x))
    y1 = max(0., min(height, y))
    x2 = max(0., min(width, x + box_width))
    y2 = max(0., min(height, y + box_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def make_preview(frames, annotations, output, fps):
    writer = None
    for frame_path, line in zip(frames, annotations):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise RuntimeError(f'Could not read {frame_path}')
        h, w = frame.shape[:2]
        box = read_box(line, w, h)
        if writer is None:
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f'Could not create preview video {output}')
        if box:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, 'DUT ground truth', (x1, max(28, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2,
                        cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Drone not visible', (24, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                        cv2.LINE_AA)
        writer.write(frame)
    if writer is not None:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames-root', type=Path, default=DEFAULT_FRAMES)
    parser.add_argument('--annotations-root', type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--preview-root', type=Path, default=DEFAULT_PREVIEWS)
    parser.add_argument('--frame-stride', type=int, default=10,
                        help='Keep every Nth frame for detector training; previews use all frames')
    parser.add_argument('--fps', type=float, default=10,
                        help='Playback frame rate for GT preview videos')
    args = parser.parse_args()
    if args.frame_stride < 1 or args.fps <= 0:
        parser.error('frame-stride and fps must be positive')

    image_dir = args.output_root / 'images/train'
    label_dir = args.output_root / 'labels/train'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    args.preview_root.mkdir(parents=True, exist_ok=True)
    summary = []

    for sequence in sorted(path for path in args.frames_root.iterdir() if path.is_dir()):
        gt_path = args.annotations_root / f'{sequence.name}_gt.txt'
        if not gt_path.is_file():
            raise FileNotFoundError(gt_path)
        frames = sorted(sequence.glob('*.jpg'))
        lines = gt_path.read_text(encoding='utf-8-sig').splitlines()
        if len(frames) != len(lines):
            raise ValueError(f'{sequence.name}: {len(frames)} frames but {len(lines)} labels')
        visible = sampled = 0
        for index, (frame_path, line) in enumerate(zip(frames, lines), start=1):
            if (index - 1) % args.frame_stride:
                continue
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise RuntimeError(f'Could not read {frame_path}')
            h, w = frame.shape[:2]
            box = read_box(line, w, h)
            output_name = f'{sequence.name}_{frame_path.stem}.jpg'
            link_or_copy(frame_path, image_dir / output_name)
            rows = []
            if box:
                x1, y1, x2, y2 = box
                rows.append(f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} '
                            f'{(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
                visible += 1
            (label_dir / f'{Path(output_name).stem}.txt').write_text(
                '\n'.join(rows), encoding='utf-8')
            sampled += 1

        preview_path = args.preview_root / f'{sequence.name}_gt.mp4'
        make_preview(frames, lines, preview_path, args.fps)
        summary.append((sequence.name, len(frames), sampled, visible, preview_path))

    yaml_path = args.output_root / 'dataset.yaml'
    yaml_path.write_text(
        f'path: {args.output_root.as_posix()}\ntrain: images/train\n'
        'val: images/val\nnames:\n  0: drone\n', encoding='utf-8')
    print(f'Training frames: {sum(item[2] for item in summary)}; '
          f'visible labels: {sum(item[3] for item in summary)}')
    for name, total, sampled, visible, preview in summary:
        print(f'{name}: {total} frames, {sampled} sampled, {visible} visible labels; '
              f'preview={preview}')
    print(f'Tracking YOLO data: {args.output_root}')


if __name__ == '__main__':
    main()
