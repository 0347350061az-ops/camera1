"""Assemble a separate multi-source YOLO training list without touching test data."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_YAML = ROOT / 'data/datasets/dut_anti_uav_tiles960_small_occlusion_focus_reviewed_20261206/dataset.yaml'
DEFAULT_MCL_TILES = ROOT / 'data/datasets/external_usc_mcl_drone_tiles960_20261207'
DEFAULT_HARDCASE = ROOT / 'data/datasets/user_camera_hardcase_20261207_v2'
DEFAULT_OUTPUT = ROOT / 'data/datasets/drone_multi_video_mcl_hardcase_v2_20261207'


def lines(path):
    return [line.strip().strip('"') for line in path.read_text(encoding='utf-8-sig').splitlines()
            if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-yaml', type=Path, default=DEFAULT_BASE_YAML)
    parser.add_argument('--mcl-tiles', type=Path, default=DEFAULT_MCL_TILES)
    parser.add_argument('--hardcase', type=Path, default=DEFAULT_HARDCASE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--mcl-positive-repeats', type=int, default=2)
    parser.add_argument('--mcl-background-repeats', type=int, default=1)
    parser.add_argument('--hardcase-repeats', type=int, default=16)
    args = parser.parse_args()
    # Keep generated YAML paths absolute even when the caller supplies a
    # workspace-relative --output path. Ultralytics resolves `train` relative
    # to the YAML `path`, so a relative train-list path would be joined twice.
    args.base_yaml = args.base_yaml.resolve()
    args.mcl_tiles = args.mcl_tiles.resolve()
    args.hardcase = args.hardcase.resolve()
    args.output = args.output.resolve()
    for value in (args.mcl_positive_repeats, args.mcl_background_repeats, args.hardcase_repeats):
        if value < 1:
            parser.error('repeat counts must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.base_yaml.read_text(encoding='utf-8-sig'))
    base_root = Path(config['path'])
    if not base_root.is_absolute():
        base_root = (args.base_yaml.parent / base_root).resolve()
    train_entries = config['train'] if isinstance(config['train'], list) else [config['train']]
    base_list_files = [((base_root / entry) if not Path(entry).is_absolute() else Path(entry)).resolve()
                       for entry in train_entries]
    base_images = [path for list_path in base_list_files for path in lines(list_path)]
    base_images = [str(Path(path).resolve()) for path in base_images]

    mcl_manifest = args.mcl_tiles / 'train_tile_manifest.csv'
    mcl_rows = list(csv.DictReader(mcl_manifest.open(encoding='utf-8-sig')))
    mcl_images, mcl_counts = [], Counter()
    for row in mcl_rows:
        image = Path(row['output_image']).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        role = row['role']
        repeat = (args.mcl_positive_repeats if role == 'positive'
                  else args.mcl_background_repeats)
        mcl_images.extend([str(image)] * repeat)
        mcl_counts[role] += 1

    hardcase_images = sorted((args.hardcase / 'images/train').glob('*.jpg'))
    if len(hardcase_images) < 1:
        raise RuntimeError(f'No reviewed hard-case frames found under {args.hardcase}')
    hardcase_rows = list(csv.DictReader((args.hardcase / 'annotation_manifest.csv').open(encoding='utf-8-sig')))
    hardcase_names = {str(Path(row['image']).resolve()) for row in hardcase_rows}
    if hardcase_names != {str(path.resolve()) for path in hardcase_images}:
        raise RuntimeError('Hard-case manifest/image set does not match; refusing to assemble')
    hardcase_images_repeated = [str(image.resolve()) for image in hardcase_images
                                for _ in range(args.hardcase_repeats)]

    combined = base_images + mcl_images + hardcase_images_repeated
    list_path = args.output / 'train_mixed.txt'
    list_path.write_text('\n'.join(combined) + '\n', encoding='utf-8')
    val = config['val']
    if isinstance(val, list):
        val = [str((base_root / item).resolve() if not Path(item).is_absolute() else Path(item).resolve())
               for item in val]
    elif not Path(val).is_absolute():
        val = str((base_root / val).resolve())
    mixed_config = {'path': base_root.as_posix(), 'train': list_path.as_posix(),
                    'val': val, 'names': config['names']}
    yaml_path = args.output / 'dataset.yaml'
    yaml_path.write_text(yaml.safe_dump(mixed_config, sort_keys=False), encoding='utf-8')
    report = {
        'base_dataset_yaml': str(args.base_yaml.resolve()),
        'base_training_entries': len(base_images),
        'mcl_tile_manifest': str(mcl_manifest.resolve()),
        'mcl_tile_counts_once': dict(mcl_counts),
        'mcl_positive_repeats': args.mcl_positive_repeats,
        'mcl_background_repeats': args.mcl_background_repeats,
        'hardcase_manifest': str((args.hardcase / 'annotation_manifest.csv').resolve()),
        'hardcase_unique_images': len(hardcase_images),
        'hardcase_repeats_each': args.hardcase_repeats,
        'combined_train_entries': len(combined),
        'validation_path_unchanged': val,
        'test_partition_modified_or_added_to_training': False,
        'train_list': str(list_path.resolve()), 'dataset_yaml': str(yaml_path.resolve()),
    }
    (args.output / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
