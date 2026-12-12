"""Prepare DUT Anti-UAV detection labels and fine-tune the drone YOLO checkpoint."""
import argparse
import hashlib
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/datasets/dut-anti-uav/detection'
PREPARED = ROOT / 'data/datasets/dut_anti_uav_yolo'
BASE_WEIGHTS = 'yolo26n.pt'
DRONE_WEIGHTS = ROOT / 'data/models/yolo26n-drone-detector-dut.pt'
OUTPUT_WEIGHTS = ROOT / 'data/models/yolo26n-drone-detector-dut-kaggle.pt'


def prepare_split(split):
    image_source = SOURCE / split / 'img'
    xml_source = SOURCE / split / 'xml'
    image_dest = PREPARED / 'images' / split
    label_dest = PREPARED / 'labels' / split
    image_dest.mkdir(parents=True, exist_ok=True)
    label_dest.mkdir(parents=True, exist_ok=True)
    count, boxes = 0, 0
    for image in sorted(image_source.glob('*.jpg')):
        annotation_path = xml_source / f'{image.stem}.xml'
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        annotation = ET.parse(annotation_path).getroot()
        size = annotation.find('size')
        width = float(size.findtext('width'))
        height = float(size.findtext('height'))
        if width <= 0 or height <= 0:
            raise ValueError(f'Invalid image dimensions in {annotation_path}')
        rows = []
        for obj in annotation.findall('object'):
            box = obj.find('bndbox')
            if box is None:
                continue
            x1 = max(0., min(width, float(box.findtext('xmin'))))
            y1 = max(0., min(height, float(box.findtext('ymin'))))
            x2 = max(0., min(width, float(box.findtext('xmax'))))
            y2 = max(0., min(height, float(box.findtext('ymax'))))
            if x2 <= x1 or y2 <= y1:
                continue
            xc, yc = (x1+x2)/(2*width), (y1+y2)/(2*height)
            bw, bh = (x2-x1)/width, (y2-y1)/height
            rows.append(f'0 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}')
        destination = image_dest / image.name
        if not destination.exists():
            shutil.copy2(image, destination)
        (label_dest / f'{image.stem}.txt').write_text('\n'.join(rows), encoding='utf-8')
        count += 1
        boxes += len(rows)
    if count == 0:
        raise RuntimeError(f'No images found for {split}: {image_source}')
    return {'images': count, 'boxes': boxes}


def prepare_kaggle_images(source_root):
    """Add the Kaggle Drone Dataset (UAV) VOC images to training only.

    The Kaggle archive contains both YOLO and VOC exports. Use VOC once so
    the same photographs are not duplicated in the training set.
    """
    source_root = Path(source_root)
    voc_root = source_root / 'dataset_xml_format'
    if not voc_root.is_dir():
        voc_root = source_root
    annotation_paths = sorted(voc_root.rglob('*.xml'))
    if not annotation_paths:
        raise FileNotFoundError(f'No VOC XML annotations found under {source_root}')
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    image_map = {}
    for image in voc_root.rglob('*'):
        if image.is_file() and image.suffix.lower() in image_extensions:
            image_map.setdefault(image.stem.lower(), image)

    image_dest = PREPARED / 'images' / 'train'
    label_dest = PREPARED / 'labels' / 'train'
    image_dest.mkdir(parents=True, exist_ok=True)
    label_dest.mkdir(parents=True, exist_ok=True)
    images = boxes = 0
    for annotation_path in annotation_paths:
        annotation = ET.parse(annotation_path).getroot()
        filename = annotation.findtext('filename')
        image = (annotation_path.parent / Path(filename).name if filename else None)
        if image is None or not image.is_file():
            image = image_map.get(annotation_path.stem.lower())
        if image is None or not image.is_file():
            continue
        size = annotation.find('size')
        if size is None:
            continue
        width, height = float(size.findtext('width') or 0), float(size.findtext('height') or 0)
        if width <= 0 or height <= 0:
            continue
        rows = []
        for obj in annotation.findall('object'):
            item = obj.find('bndbox')
            if item is None:
                continue
            x1 = max(0., min(width, float(item.findtext('xmin') or 0)))
            y1 = max(0., min(height, float(item.findtext('ymin') or 0)))
            x2 = max(0., min(width, float(item.findtext('xmax') or 0)))
            y2 = max(0., min(height, float(item.findtext('ymax') or 0)))
            if x2 <= x1 or y2 <= y1:
                continue
            rows.append(f'0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} '
                        f'{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}')
        # Keep filenames unique even when different folders reuse a stem.
        digest = hashlib.sha1(str(annotation_path.relative_to(voc_root)).encode()).hexdigest()[:10]
        name = f'kaggle_{digest}_{image.name}'
        shutil.copy2(image, image_dest / name)
        (label_dest / f'{Path(name).stem}.txt').write_text('\n'.join(rows), encoding='utf-8')
        images += 1
        boxes += len(rows)
    if images == 0:
        raise RuntimeError(f'No paired VOC images and annotations found under {source_root}')
    return {'images': images, 'boxes': boxes}


def prepare_tracking_frames(tracking_root):
    """Add pre-sampled tracking frames and their GT boxes to the train split."""
    tracking_root = Path(tracking_root)
    source_images = tracking_root / 'images/train'
    source_labels = tracking_root / 'labels/train'
    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(f'Expected images/train and labels/train under {tracking_root}')
    image_dest = PREPARED / 'images/train'
    label_dest = PREPARED / 'labels/train'
    image_dest.mkdir(parents=True, exist_ok=True)
    label_dest.mkdir(parents=True, exist_ok=True)
    images = boxes = 0
    for image in sorted(source_images.iterdir()):
        if not image.is_file() or image.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        label = source_labels / f'{image.stem}.txt'
        if not label.is_file():
            raise FileNotFoundError(label)
        name = f'tracking_{image.name}'
        destination = image_dest / name
        if not destination.exists():
            try:
                os.link(image, destination)
            except OSError:
                shutil.copy2(image, destination)
        rows = label.read_text(encoding='utf-8').splitlines()
        (label_dest / f'{Path(name).stem}.txt').write_text('\n'.join(rows), encoding='utf-8')
        images += 1
        boxes += len([row for row in rows if row.strip()])
    if images == 0:
        raise RuntimeError(f'No tracking frames found under {source_images}')
    return {'images': images, 'boxes': boxes}


def prepare_dataset(kaggle_root=None, tracking_root=None):
    stats = {split: prepare_split(split) for split in ('train', 'val')}
    if kaggle_root is not None:
        stats['kaggle_extra_train'] = prepare_kaggle_images(kaggle_root)
    if tracking_root is not None:
        stats['tracking_extra_train'] = prepare_tracking_frames(tracking_root)
    data_yaml = PREPARED / 'dataset.yaml'
    base = PREPARED.as_posix()
    data_yaml.write_text(
        f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n",
        encoding='utf-8')
    print(f'Prepared {stats}; dataset config: {data_yaml}', flush=True)
    return data_yaml


def train(args):
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'runtime/ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runtime/matplotlib'))
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this fine-tuning run')
    initial_weights = args.initial_weights
    if initial_weights is None:
        initial_weights = DRONE_WEIGHTS if DRONE_WEIGHTS.is_file() else BASE_WEIGHTS
    if isinstance(initial_weights, Path):
        if not initial_weights.is_absolute():
            initial_weights = ROOT / initial_weights
        if not initial_weights.is_file() and initial_weights.name != BASE_WEIGHTS:
            raise FileNotFoundError(initial_weights)
    if args.dataset_yaml is None:
        data_yaml = prepare_dataset(args.kaggle_root, args.tracking_root)
    else:
        data_yaml = args.dataset_yaml
        if not data_yaml.is_absolute():
            data_yaml = ROOT / data_yaml
        if not data_yaml.is_file():
            raise FileNotFoundError(data_yaml)
    project = ROOT / 'runs/drone'
    name = args.name
    if (project / name).exists():
        raise FileExistsError(f'Training output already exists: {project/name}')
    model = YOLO(str(initial_weights))
    from compare_drone_checkpoints import compare_run

    def compare_checkpoint_window(trainer):
        completed = trainer.epoch + 1
        if args.compare_every > 0 and completed % args.compare_every == 0:
            try:
                report = compare_run(project / name, export=True)
                print(f'Checkpoint comparison after epoch {completed}: {report}', flush=True)
            except (FileNotFoundError, ValueError) as exc:
                # A reporting issue should not interrupt a long training run.
                print(f'Checkpoint comparison deferred at epoch {completed}: {exc}', flush=True)

    model.add_callback('on_fit_epoch_end', compare_checkpoint_window)
    train_options = dict(data=str(data_yaml), imgsz=args.image_size, epochs=args.epochs,
                batch=args.batch, device=0, workers=2, patience=args.patience,
                optimizer='AdamW', lr0=args.learning_rate, weight_decay=.0005,
                close_mosaic=args.close_mosaic, warmup_epochs=args.warmup_epochs,
                amp=False, cache=False, seed=37,
                project=str(project), name=name, exist_ok=False,
                plots=False, save=True, save_period=1, val=True, verbose=True)
    if args.duration_hours is not None:
        train_options['time'] = args.duration_hours
        # A bounded wall-clock run should use the requested time window rather
        # than stopping early after a short validation plateau. Keep saving
        # every epoch and comparing checkpoints; final selection still uses
        # validation metrics, while patience is capped by the configured epoch
        # ceiling (the continuation task sets this high for the remaining-time
        # fine-tune).
        train_options['patience'] = max(args.patience, args.epochs)
        print(f"Wall-clock training window enabled ({args.duration_hours} h); "
              f"early-stop patience={train_options['patience']} epochs.", flush=True)
    model.train(**train_options)
    best = project / name / 'weights/best.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    output_weights = args.output_weights or OUTPUT_WEIGHTS
    if not output_weights.is_absolute():
        output_weights = ROOT / output_weights
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, output_weights)
    print(f'Fine-tuned checkpoint saved: {output_weights}', flush=True)
    # Keep the framework's best.pt as-is and emit a final metric comparison.
    comparison = compare_run(project / name, export=True)
    print(f"Checkpoint comparison saved: {comparison}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--image-size', type=int, default=640)
    parser.add_argument('--learning-rate', type=float, default=.0003)
    parser.add_argument('--warmup-epochs', type=float, default=3.0,
                        help='linear warmup duration; reduce for short fine-tuning cycles')
    parser.add_argument('--close-mosaic', type=int, default=5,
                        help='disable mosaic for this many final epochs; use 0 to keep mosaic active')
    parser.add_argument('--patience', type=int, default=8,
                        help='early-stop after this many validation epochs without improvement')
    parser.add_argument('--compare-every', type=int, default=5,
                        help='write checkpoint rankings every N completed validation epochs; 0 disables periodic reports')
    parser.add_argument('--duration-hours', type=float, default=None,
                        help='optional wall-clock training limit in hours; may stop before --epochs')
    parser.add_argument('--initial-weights', type=Path, default=None,
                        help='checkpoint to fine-tune (defaults to the existing DUT-tuned checkpoint)')
    parser.add_argument('--name', default='dut_anti_uav_yolo26n_finetune')
    parser.add_argument('--output-weights', type=Path, default=OUTPUT_WEIGHTS,
                        help='destination for the best checkpoint')
    parser.add_argument('--kaggle-root', type=Path, default=None,
                        help='optional extracted Drone Dataset (UAV) root; VOC export is used')
    parser.add_argument('--tracking-root', type=Path, default=None,
                        help='optional prepared DUT tracking frames with YOLO labels')
    parser.add_argument('--dataset-yaml', type=Path, default=None,
                        help='use a prebuilt, video-disjoint YOLO dataset config without preparing the default dataset')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.image_size, args.patience) < 1 or args.compare_every < 0:
        parser.error('epochs, batch, image-size, and patience must be positive; compare-every cannot be negative')
    if args.duration_hours is not None and args.duration_hours <= 0:
        parser.error('duration-hours must be positive when provided')
    if args.prepare_only:
        prepare_dataset(args.kaggle_root)
    else:
        train(args)


if __name__ == '__main__':
    main()
