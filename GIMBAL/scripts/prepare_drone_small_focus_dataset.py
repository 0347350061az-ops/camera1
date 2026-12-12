"""Create a separate small-drone-focused supplement from existing train tiles.

Reads only the tile train/validation manifests and labels. It never reads or
copies the held-out test partition. Source data and the active training dataset
are left untouched. Validation points at the existing video-disjoint val set.
"""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / 'data/datasets/dut_anti_uav_tiles960_video_split_20261206'
DEFAULT_OUTPUT = ROOT / 'data/datasets/dut_anti_uav_tiles960_small_focus_train_20261206'
MODEL_SIZE = 960
SMALL_SIDE_PX = 32.0


def label_boxes(path, tile_width, tile_height):
    boxes = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f'Expected 5-column YOLO box at {path}:{number}')
        class_id = int(float(values[0]))
        cx, cy, width, height = map(float, values[1:])
        model_scale = MODEL_SIZE / max(tile_width, tile_height)
        model_width = width * tile_width * model_scale
        model_height = height * tile_height * model_scale
        boxes.append((class_id, model_width, model_height))
    return boxes


def summarize(manifest_path, label_root, select_small=False):
    counts = Counter()
    selected = []
    total_boxes = 0
    with manifest_path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            image = Path(row['output_image'])
            label = label_root / f'{image.stem}.txt'
            boxes = label_boxes(label, int(row['tile_width']), int(row['tile_height']))
            small = [box for box in boxes if max(box[1], box[2]) <= SMALL_SIDE_PX]
            total_boxes += len(boxes)
            counts['tiles'] += 1
            counts['positive_tiles'] += bool(boxes)
            counts['tiles_with_small_box'] += bool(small)
            counts['small_boxes'] += len(small)
            for _, width, height in boxes:
                side = max(width, height)
                counts['box_le_32px'] += side <= 32
                counts['box_33_96px'] += 32 < side <= 96
                counts['box_gt_96px'] += side > 96
            if select_small and small:
                selected.append((row, image, label, len(boxes), len(small)))
    counts['boxes'] = total_boxes
    return counts, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output: {output}')

    train_manifest = dataset / 'train_tile_manifest.csv'
    val_manifest = dataset / 'val_tile_manifest.csv'
    train_labels = dataset / 'labels/train'
    val_labels = dataset / 'labels/val'
    train_stats, selected = summarize(train_manifest, train_labels, select_small=True)
    val_stats, _ = summarize(val_manifest, val_labels)

    out_images = output / 'images/train'
    out_labels = output / 'labels/train'
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for row, source_image, source_label, n_boxes, n_small in selected:
        target_image = out_images / source_image.name
        target_label = out_labels / source_label.name
        shutil.copy2(source_image, target_image)
        shutil.copy2(source_label, target_label)
        if hashlib.sha256(target_image.read_bytes()).hexdigest() != row['sha256']:
            raise IOError(f'Image hash changed while copying: {source_image}')
        if target_label.read_bytes() != source_label.read_bytes():
            raise IOError(f'Label changed while copying: {source_label}')
        manifest_rows.append({
            'output_image': str(target_image),
            'source_image': row['source_image'],
            'source_tile': str(source_image),
            'sha256': row['sha256'],
            'tile_width': row['tile_width'], 'tile_height': row['tile_height'],
            'all_boxes_retained': n_boxes, 'small_boxes_le_32px': n_small,
        })

    with (output / 'small_focus_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['output_image', 'source_image', 'source_tile', 'sha256', 'tile_width',
                  'tile_height', 'all_boxes_retained', 'small_boxes_le_32px']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Keep every original training tile and add each small-focus tile twice.
    # This raises small-box exposure without replacing the medium/large data.
    balanced_entries = []
    with train_manifest.open(newline='', encoding='utf-8-sig') as stream:
        balanced_entries.extend(row['output_image'] for row in csv.DictReader(stream))
    balanced_entries.extend(str(row[1]) for row in selected for _ in range(2))
    train_list = output / 'train_balanced.txt'
    train_list.write_text('\n'.join(balanced_entries) + '\n', encoding='utf-8')

    yaml_path = output / 'dataset.yaml'
    config = {
        'path': output.as_posix(),
        'train': 'train_balanced.txt',
        'val': (dataset / 'images/val').as_posix(),
        'names': {0: 'drone'},
    }
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    report = {
        'purpose': 'separate supplemental train set focused on small drone boxes',
        'model_input_size_px': MODEL_SIZE,
        'small_box_rule': 'max(box_width, box_height) <= 32 px after 960 letterbox scaling',
        'source_train_manifest': str(train_manifest),
        'source_validation_manifest': str(val_manifest),
        'source_train_stats': dict(train_stats),
        'source_validation_stats': dict(val_stats),
        'selected_focus_tiles': len(selected),
        'base_training_tiles_retained': train_stats['tiles'],
        'extra_small_focus_repeats_per_selected_tile': 2,
        'balanced_train_list_entries': len(balanced_entries),
        'small_focus_exposures_in_balanced_train_list': len(selected) * 3,
        'all_original_boxes_retained_on_selected_tiles': True,
        'validation_reuses_existing_video_disjoint_validation_images': config['val'],
        'held_out_test_read_or_copied': False,
        'occlusion_metadata_available': False,
        'occlusion_note': 'YOLO labels contain class and box coordinates only; partial/total occlusion cannot be reliably separated from these files.',
        'training_yaml': str(yaml_path),
    }
    (output / 'preparation_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
