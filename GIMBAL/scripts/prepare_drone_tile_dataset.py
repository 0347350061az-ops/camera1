"""Build a separate YOLO dataset tiled like the deployed DroneDetector.

Original images, labels, validation split, and held-out test data are left
untouched. Training/validation are tiled at native resolution with one
positive tile per GT center plus one deterministic background tile per image.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'data/datasets/external_drone_thesis_cc0_yolo/dataset_plus_existing.yaml'
DEFAULT_OUTPUT = ROOT / 'data/datasets/dut_anti_uav_tiles960_video_split_20261206'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def resolve_path(value, base):
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def label_root(image_root):
    parts = list(image_root.parts)
    for index, part in enumerate(parts):
        if part.lower() == 'images':
            parts[index] = 'labels'
            return Path(*parts)
    raise ValueError(f'Image directory must contain an images component: {image_root}')


def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1. - overlap)))
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def read_yolo_labels(path, width, height):
    if not path.is_file():
        raise FileNotFoundError(path)
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f'Expected 5 YOLO values in {path}:{line_number}')
        class_id = int(float(values[0]))
        cx, cy, bw, bh = map(float, values[1:])
        x1 = max(0., min(width, (cx - bw / 2) * width))
        y1 = max(0., min(height, (cy - bh / 2) * height))
        x2 = max(0., min(width, (cx + bw / 2) * width))
        y2 = max(0., min(height, (cy + bh / 2) * height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'Invalid box in {path}:{line_number}')
        boxes.append((class_id, x1, y1, x2, y2))
    return boxes


def intersection(box, tile_box):
    _, x1, y1, x2, y2 = box
    tx1, ty1, tx2, ty2 = tile_box
    left, top, right, bottom = max(x1, tx1), max(y1, ty1), min(x2, tx2), min(y2, ty2)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def make_tile_label(boxes, tile_box):
    tx1, ty1, tx2, ty2 = tile_box
    tile_w, tile_h = tx2 - tx1, ty2 - ty1
    rows = []
    for box in boxes:
        clipped = intersection(box, tile_box)
        if clipped is None:
            continue
        left, top, right, bottom = clipped
        bw, bh = (right - left) / tile_w, (bottom - top) / tile_h
        cx, cy = ((left + right) / 2 - tx1) / tile_w, ((top + bottom) / 2 - ty1) / tile_h
        rows.append(f'{box[0]} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}')
    return rows


def tile_split(split, image_roots, output_root, tile, overlap):
    output_images = output_root / 'images' / split
    output_labels = output_root / 'labels' / split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / f'{split}_tile_manifest.csv'
    fields = ['output_image', 'source_image', 'source_width', 'source_height', 'tile_x',
              'tile_y', 'tile_width', 'tile_height', 'source_boxes', 'tile_boxes',
              'role', 'sha256']
    stats = {'source_images': 0, 'source_boxes': 0, 'tiles_written': 0,
             'positive_tiles': 0, 'negative_tiles': 0}
    with manifest_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for image_root in image_roots:
            labels_root = label_root(image_root)
            images = sorted(p for p in image_root.rglob('*')
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            for image_path in images:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f'Cannot read image: {image_path}')
                height, width = image.shape[:2]
                relative = image_path.relative_to(image_root)
                label_path = labels_root / relative.with_suffix('.txt')
                boxes = read_yolo_labels(label_path, width, height)
                xs, ys = tile_starts(width, tile, overlap), tile_starts(height, tile, overlap)
                tiles = [(x, y, min(width, x + tile), min(height, y + tile))
                         for y in ys for x in xs]

                # Assign each visible GT object to the crop that contains its
                # center and retains the largest visible area.
                positive = set()
                for box in boxes:
                    cx, cy = (box[1] + box[3]) / 2, (box[2] + box[4]) / 2
                    candidates = [i for i, t in enumerate(tiles)
                                  if t[0] <= cx <= t[2] and t[1] <= cy <= t[3]]
                    if not candidates:
                        candidates = [i for i, t in enumerate(tiles)
                                      if intersection(box, t) is not None]
                    if candidates:
                        chosen = max(candidates, key=lambda i: (
                            (lambda v: (v[2] - v[0]) * (v[3] - v[1]))(
                                intersection(box, tiles[i])), -i))
                        positive.add(chosen)

                negative = [i for i, t in enumerate(tiles)
                            if i not in positive and not any(intersection(box, t) for box in boxes)]
                selected = [(i, 'positive') for i in sorted(positive)]
                if negative:
                    seed_text = f'{split}|{image_path.resolve()}'
                    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'little')
                    selected.append((random.Random(seed).choice(negative), 'background'))
                elif not positive:
                    selected.append((0, 'background'))

                stats['source_images'] += 1
                stats['source_boxes'] += len(boxes)
                for index, role in selected:
                    x1, y1, x2, y2 = tiles[index]
                    crop = image[y1:y2, x1:x2]
                    rows = make_tile_label(boxes, tiles[index])
                    identity = f'{split}|{image_path.resolve()}|{index}|{x1}|{y1}'
                    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
                    name = f'{digest}.jpg'
                    out_image = output_images / name
                    out_label = output_labels / f'{Path(name).stem}.txt'
                    if not cv2.imwrite(str(out_image), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise RuntimeError(f'Cannot write tile: {out_image}')
                    out_label.write_text('\n'.join(rows), encoding='utf-8')
                    tile_hash = hashlib.sha256(out_image.read_bytes()).hexdigest()
                    writer.writerow({
                        'output_image': str(out_image), 'source_image': str(image_path),
                        'source_width': width, 'source_height': height,
                        'tile_x': x1, 'tile_y': y1, 'tile_width': x2 - x1,
                        'tile_height': y2 - y1, 'source_boxes': len(boxes),
                        'tile_boxes': len(rows), 'role': role, 'sha256': tile_hash,
                    })
                    stats['tiles_written'] += 1
                    stats['positive_tiles' if rows else 'negative_tiles'] += 1
                if stats['source_images'] % 1000 == 0:
                    print(f'{split}: tiled {stats["source_images"]}/{len(images)} from current source root',
                          flush=True)
    return stats, manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-yaml', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--tile-size', type=int, default=960)
    parser.add_argument('--overlap', type=float, default=.15)
    args = parser.parse_args()
    source_yaml = args.source_yaml.resolve()
    output_root = args.output.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output: {output_root}')
    if args.tile_size < 1 or not 0 <= args.overlap < 1:
        parser.error('tile-size must be positive and overlap must be in [0, 1)')

    config = yaml.safe_load(source_yaml.read_text(encoding='utf-8'))
    base = resolve_path(config.get('path', source_yaml.parent), source_yaml.parent)
    train_entries = config['train'] if isinstance(config['train'], list) else [config['train']]
    val_entries = config['val'] if isinstance(config['val'], list) else [config['val']]
    train_roots = [resolve_path(entry, base) for entry in train_entries]
    val_roots = [resolve_path(entry, base) for entry in val_entries]

    train_stats, train_manifest = tile_split('train', train_roots, output_root,
                                             args.tile_size, args.overlap)
    val_stats, val_manifest = tile_split('val', val_roots, output_root,
                                         args.tile_size, args.overlap)
    test_entry = config.get('test')
    test_roots = ([resolve_path(entry, base) for entry in test_entry]
                  if isinstance(test_entry, list) else
                  [resolve_path(test_entry, base)] if test_entry else [])
    train_val_config = {
        'path': output_root.as_posix(),
        'train': 'images/train', 'val': 'images/val',
        'names': config['names'],
    }
    train_val_yaml = output_root / 'dataset_trainval.yaml'
    train_val_yaml.write_text(yaml.safe_dump(train_val_config, sort_keys=False), encoding='utf-8')
    # The training YAML deliberately contains only train/validation. Keep the
    # held-out test path in the preparation report as provenance, never in the
    # config consumed by model.train().
    data_config = dict(train_val_config)
    output_yaml = output_root / 'dataset.yaml'
    output_root.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(yaml.safe_dump(data_config, sort_keys=False), encoding='utf-8')
    report = {
        'source_yaml': str(source_yaml), 'output_yaml': str(output_yaml),
        'training_yaml_without_test': str(train_val_yaml),
        'tile_size': args.tile_size, 'overlap': args.overlap,
        'train': train_stats, 'val': val_stats,
        'test_paths_untouched': [str(p) for p in test_roots],
        'train_manifest': str(train_manifest), 'val_manifest': str(val_manifest),
        'note': 'Only GT-center tiles plus one deterministic background tile per source image are included.',
    }
    (output_root / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
