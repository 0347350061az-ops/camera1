"""Build a separate drone small/occlusion-context training composition.

Only train-split tracking annotations and train tile manifests are consumed.
Zero-box frames are excluded from this focused training list because some
appear to retain a partially visible drone at the image edge. Existing labels
are copied unchanged; validation remains video-disjoint and test is excluded.
"""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DATASET = ROOT / 'data/datasets/dut_anti_uav_video_split_alltrainframes_20261204'
TILE_DATASET = ROOT / 'data/datasets/dut_anti_uav_tiles960_video_split_20261206'
SMALL_DATASET = ROOT / 'data/datasets/dut_anti_uav_tiles960_small_focus_train_20261206'
OUTPUT = ROOT / 'data/datasets/dut_anti_uav_tiles960_small_occlusion_focus_reviewed_20261206'


def read_train_tracking_rows(manifest):
    rows = []
    with manifest.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['split'] == 'train':
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output: {output}')

    frame_rows = read_train_tracking_rows(SPLIT_DATASET / 'tracking_frame_manifest.csv')
    frames_by_video = defaultdict(list)
    for row in frame_rows:
        frames_by_video[row['video']].append(row)
    for rows in frames_by_video.values():
        rows.sort(key=lambda row: int(row['frame_index_1based']))
    excluded_zero_box_rows = [row for row in frame_rows if row['visible'] != '1']

    # source basename -> tile rows, from train manifest only
    tiles_by_source = defaultdict(list)
    with (TILE_DATASET / 'train_tile_manifest.csv').open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            tiles_by_source[Path(row['source_image']).name].append(row)

    selected = {}
    run_counts = Counter()
    excluded_hidden_counts = Counter()
    pre_counts = Counter()
    post_counts = Counter()

    def add_tiles(video, frame_row, state):
        basename = f"track_{video}_{frame_row['filename']}"
        matching = tiles_by_source.get(basename, [])
        matching = [row for row in matching if row['role'] == 'positive']
        if not matching:
            raise ValueError(f'Missing positive train tile for visible context {basename} ({state})')
        for row in matching:
            if int(row['tile_boxes']) <= 0:
                raise ValueError(f'Visible context tile has no positive box: {basename}')
            selected[row['output_image']] = {
                'row': row, 'video': video,
                'frame_index_1based': int(frame_row['frame_index_1based']),
                'state': state,
            }

    # Exclude zero-box frames from the future train list. Preserve only reliable
    # positive examples immediately before disappearance and after return.
    for video, rows in frames_by_video.items():
        visible = [row['visible'] == '1' for row in rows]
        hidden_indices = [i for i, is_visible in enumerate(visible) if not is_visible]
        excluded_hidden_counts[video] += len(hidden_indices)

        i = 0
        while i < len(rows):
            if visible[i]:
                i += 1
                continue
            start = i
            while i < len(rows) and not visible[i]:
                i += 1
            end = i - 1
            run_counts[video] += 1
            for j in range(max(0, start - 2), start):
                if visible[j]:
                    add_tiles(video, rows[j], 'pre_disappearance_visible')
                    pre_counts[video] += 1
            for j in range(i, min(len(rows), i + 5)):
                if not visible[j]:
                    break
                add_tiles(video, rows[j], 'post_reappearance_visible')
                post_counts[video] += 1

    image_dir, label_dir = output / 'images/train', output / 'labels/train'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    occlusion_rows = []
    for source_text, item in selected.items():
        source_image = Path(source_text)
        source_label = TILE_DATASET / 'labels/train' / f'{source_image.stem}.txt'
        target_image = image_dir / source_image.name
        target_label = label_dir / source_label.name
        shutil.copy2(source_image, target_image)
        shutil.copy2(source_label, target_label)
        if source_label.read_bytes() != target_label.read_bytes():
            raise IOError(f'Label changed while copying: {source_label}')
        row = item['row']
        occlusion_rows.append({
            'output_image': str(target_image), 'source_tile': str(source_image),
            'source_frame_image': row['source_image'], 'video': item['video'],
            'frame_index_1based': item['frame_index_1based'],
            'context_state': item['state'], 'tile_role': row['role'],
            'tile_boxes': row['tile_boxes'], 'sha256': row['sha256'],
        })

    excluded_manifest = output / 'excluded_zero_box_frames.csv'
    with excluded_manifest.open('w', newline='', encoding='utf-8') as stream:
        fields = ['video', 'frame_index_1based', 'image', 'reason']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in excluded_zero_box_rows:
            writer.writerow({
                'video': row['video'], 'frame_index_1based': row['frame_index_1based'],
                'image': row['image'],
                'reason': 'zero-box GT may still show a partial drone at an image edge; excluded pending reliable annotation',
            })

    with (output / 'occlusion_context_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['output_image', 'source_tile', 'source_frame_image', 'video',
                  'frame_index_1based', 'context_state', 'tile_role', 'tile_boxes', 'sha256']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(occlusion_rows, key=lambda row: (row['video'], row['frame_index_1based'])))

    hidden_source_names = {
        f"track_{row['video']}_{row['filename']}"
        for row in frame_rows if row['visible'] != '1'
    }
    base_train = []
    excluded_base_tiles = 0
    with (TILE_DATASET / 'train_tile_manifest.csv').open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if Path(row['source_image']).name in hidden_source_names:
                if int(row['tile_boxes']) != 0:
                    raise ValueError(f'A zero-box source frame has a positive tile: {row["source_image"]}')
                excluded_base_tiles += 1
                continue
            base_train.append(row['output_image'])
    small_focus = []
    with (SMALL_DATASET / 'small_focus_manifest.csv').open(newline='', encoding='utf-8-sig') as stream:
        small_focus = [row['output_image'] for row in csv.DictReader(stream)]
    occlusion_focus = [row['output_image'] for row in occlusion_rows]
    # Full base once, small-box supplement twice, and occlusion-context tiles
    # once extra. Existing validation remains untouched and video-disjoint.
    entries = base_train + [path for path in small_focus for _ in range(2)] + occlusion_focus
    train_list = output / 'train_balanced.txt'
    train_list.write_text('\n'.join(entries) + '\n', encoding='utf-8')
    config = {
        'path': output.as_posix(), 'train': 'train_balanced.txt',
        'val': (TILE_DATASET / 'images/val').as_posix(), 'names': {0: 'drone'},
    }
    (output / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    state_counts = Counter(row['context_state'] for row in occlusion_rows)
    report = {
        'purpose': 'small-drone and visible reappearance-context training supplement',
        'source_tracking_manifest': str(SPLIT_DATASET / 'tracking_frame_manifest.csv'),
        'source_tile_manifest': str(TILE_DATASET / 'train_tile_manifest.csv'),
        'included_video_split': 'train only',
        'hidden_semantics': 'source marks zero-box frames as not visible but does not distinguish complete occlusion from out-of-view absence; visual samples showed edge-visible drones, so all such frames are excluded from the curated train list',
        'visual_review': {
            'transition_contact_sheet': str(ROOT / 'runs/dataset_previews/occlusion_context_train_review.jpg'),
            'edge_zoom_sheet': str(ROOT / 'runs/dataset_previews/occlusion_hidden_edge_zoom.jpg'),
            'examples_of_edge_visible_drone_with_zero_box': [
                'video08/00193.jpg', 'video08/00220.jpg', 'video08/00318.jpg',
                'video08/00346.jpg', 'video08/01283.jpg',
            ],
            'decision': 'exclude all zero-box train tracking frames from curated train list; do not infer empty labels are reliable',
        },
        'excluded_zero_box_frames_by_video': dict(excluded_hidden_counts),
        'excluded_zero_box_frames_manifest': str(excluded_manifest),
        'excluded_ambiguous_zero_box_tiles_from_base_train': excluded_base_tiles,
        'zero_box_intervals_by_video': dict(run_counts),
        'visible_context_frames_before_hidden_by_video': dict(pre_counts),
        'visible_reappearance_context_frames_by_video': dict(post_counts),
        'selected_tile_count': len(occlusion_rows),
        'selected_tile_counts_by_context_state': dict(state_counts),
        'base_training_tile_entries_retained': len(base_train),
        'small_focus_tile_count': len(small_focus),
        'extra_small_focus_repeats_per_tile': 2,
        'positive_reappearance_context_tiles_added_once': len(occlusion_focus),
        'balanced_train_list_entries': len(entries),
        'validation': config['val'],
        'test_partition_read_for_training_or_modified': False,
        'all_source_labels_copied_unchanged': True,
        'training_yaml': str(output / 'dataset.yaml'),
    }
    (output / 'preparation_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
