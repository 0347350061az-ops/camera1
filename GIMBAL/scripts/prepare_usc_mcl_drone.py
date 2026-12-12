"""Convert the labeled USC MCL ground-camera drone sequences to YOLO format.

The USC archive is split by complete video sequence. The two sequences named
Drone_test* stay in the archive and are never copied into train/validation.
Annotations are documented as pixel xywh on images sampled every 15 frames.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / 'data/datasets/external_usc_mcl_drone/source/usc_drone_001.zip'
DEFAULT_OUTPUT = ROOT / 'data/datasets/external_usc_mcl_drone_yolo_20261207'
TEST_SEQUENCES = {'Drone_test', 'Drone_test1'}
VAL_SEQUENCE = 'Drone_frames'
FRAME_STRIDE = 15


def parse_xywh(line, where):
    fields = [part.strip() for part in line.replace('\t', ',').split(',')]
    if len(fields) != 4:
        fields = line.split()
    if len(fields) != 4:
        raise ValueError(f'Expected x,y,w,h in {where}: {line!r}')
    return tuple(float(value) for value in fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty dataset: {output}')

    (output / 'images/train').mkdir(parents=True, exist_ok=True)
    (output / 'images/val').mkdir(parents=True, exist_ok=True)
    (output / 'labels/train').mkdir(parents=True, exist_ok=True)
    (output / 'labels/val').mkdir(parents=True, exist_ok=True)
    records, stats = [], {}
    with ZipFile(archive) as source:
        entries = set(source.namelist())
        sequences = sorted({PurePosixPath(name).parts[0] for name in entries
                            if len(PurePosixPath(name).parts) >= 3
                            and PurePosixPath(name).parts[1] == 'img'
                            and PurePosixPath(name).suffix.lower() == '.jpg'})
        if not sequences:
            raise RuntimeError(f'No sequence images found in {archive}')
        if VAL_SEQUENCE not in sequences:
            raise RuntimeError(f'Required sequence-level validation video missing: {VAL_SEQUENCE}')
        for sequence in sequences:
            if sequence in TEST_SEQUENCES:
                stats[sequence] = {'partition': 'reserved_test_unread', 'images_copied': 0}
                continue
            ann_name = next((name for name in (
                f'{sequence}/img/groundtruth_rect.txt',
                f'{sequence}/img/ground-truth.txt',
            ) if name in entries), None)
            if ann_name is None:
                raise FileNotFoundError(f'No per-sequence groundtruth_rect.txt in {sequence}')
            rows = [parse_xywh(line, f'{ann_name}:{i+1}')
                    for i, line in enumerate(source.read(ann_name).decode('utf-8-sig').splitlines())
                    if line.strip()]
            jpgs = {}
            prefix = f'{sequence}/img/'
            for name in entries:
                path = PurePosixPath(name)
                if name.startswith(prefix) and path.suffix.lower() == '.jpg':
                    try:
                        jpgs[int(path.stem)] = name
                    except ValueError:
                        continue
            split = 'val' if sequence == VAL_SEQUENCE else 'train'
            copied = boxes = empty = 0
            for row_index, (x, y, bw, bh) in enumerate(rows):
                frame_number = 1 + row_index * FRAME_STRIDE
                member = jpgs.get(frame_number)
                if member is None:
                    raise FileNotFoundError(
                        f'{sequence}: annotation row {row_index} maps to missing '
                        f'1-based frame {frame_number} (15-frame label stride)')
                image_name = f'{sequence}_{frame_number:05d}.jpg'
                image_dest = output / 'images' / split / image_name
                image_dest.write_bytes(source.read(member))
                image = cv2.imread(str(image_dest), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f'Cannot decode extracted image {image_dest}')
                height, width = image.shape[:2]
                if (x, y, bw, bh) == (0., 0., 0., 0.):
                    label_text = ''
                    empty += 1
                else:
                    if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x + bw > width + 2 or y + bh > height + 2:
                        raise ValueError(f'Out-of-frame or invalid box in {ann_name}:{row_index+1}: '
                                         f'{(x, y, bw, bh)} for {width}x{height}')
                    x = max(0., min(x, width - 1.))
                    y = max(0., min(y, height - 1.))
                    bw = min(bw, width - x)
                    bh = min(bh, height - y)
                    xc, yc = (x + bw/2) / width, (y + bh/2) / height
                    label_text = f'0 {xc:.8f} {yc:.8f} {bw/width:.8f} {bh/height:.8f}'
                    boxes += 1
                label_path = output / 'labels' / split / f'{Path(image_name).stem}.txt'
                label_path.write_text(label_text, encoding='utf-8')
                records.append({
                    'sequence': sequence, 'partition': split,
                    'source_archive_member': member,
                    'source_frame_number_1based': frame_number,
                    'annotation_row_0based': row_index,
                    'source_annotation_xywh_pixels': [x, y, bw, bh],
                    'source_width': width, 'source_height': height,
                    'source_label_stride_frames': FRAME_STRIDE,
                    'image': str(image_dest), 'label': str(label_path),
                })
                copied += 1
            stats[sequence] = {
                'partition': split, 'annotation_rows': len(rows),
                'images_copied': copied, 'positive_boxes': boxes,
                'empty_labels': empty, 'source_fps': 15,
            }

    manifest = output / 'source_frame_manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v
                             for k, v in row.items()})
    config = {'path': output.as_posix(), 'train': 'images/train',
              'val': 'images/val', 'names': {0: 'drone'}}
    yaml_path = output / 'dataset.yaml'
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (output / 'USC_MCL_LICENSE.txt').write_text(
        'Source: https://mcl.usc.edu/mcl-drone-dataset/\n\n'
        'Copyright (c) 2019, University of Southern California\n'
        'Permission is hereby granted, free of charge, to any person obtaining a copy of the database and associated documentation files (the “USC DRONE DATASET”), to deal in the database without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, and/or sell copies of the database, and to permit persons to whom the database is furnished to do so, provided that the above copyright notice(s) and this paragraph and the following two paragraphs appear in all copies of the USC DRONE DATASET and in supporting documentation.\n\n'
        'IN NO EVENT SHALL THE UNIVERSITY OF SOUTHERN CALIFORNIA BE LIABLE TO ANY PARTY FOR DIRECT, INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING LOST PROFITS, ARISING OUT OF THE USE OF THE USC DRONE DATASET, EVEN IF THE UNIVERSITY OF SOUTHERN CALIFORNIA HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.\n\n'
        'THE UNIVERSITY OF SOUTHERN CALIFORNIA SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE OR NON-INFRINGEMENT. THE USC DRONE DATASET PROVIDED HEREUNDER IS ON AN “AS IS” BASIS, AND THE UNIVERSITY OF SOUTHERN CALIFORNIA HAS NO OBLIGATIONS TO PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.\n',
        encoding='utf-8')
    report = {
        'source_archive': str(archive), 'source_dataset': 'USC MCL drone dataset',
        'source_frames_per_second': 15,
        'annotation_source_stride_frames': FRAME_STRIDE,
        'annotation_format_source': 'x,y,width,height in original image pixels',
        'yolo_class': {0: 'drone'}, 'validation_is_video_disjoint': True,
        'validation_sequences': [VAL_SEQUENCE],
        'training_sequences': [s for s, v in stats.items() if v.get('partition') == 'train'],
        'reserved_test_sequences_not_extracted': sorted(TEST_SEQUENCES),
        'sequence_stats': stats, 'manifest': str(manifest),
        'dataset_yaml': str(yaml_path),
        'note': 'Only user-labeled frames were copied; annotations were mapped to 1-based image numbers 1,16,31,...; image pixels and source labels were retained.',
    }
    (output / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
