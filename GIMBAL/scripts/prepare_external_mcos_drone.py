"""Prepare a small, video-disjoint CC0 drone-video supplement for YOLO.

The upstream MATLAB ground-truth arrays are one-based and contain a leading
None at index 0. This script checks that convention against the video frame
count, then aligns video frame i with GT row i+1.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
from mcos_decoder import load_groundtruth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data/datasets/external_drone_thesis_cc0/raw/Video_V"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/datasets/external_drone_thesis_cc0_yolo"),
    )
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1")

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    images_dir = output_root / "images" / "train"
    labels_dir = output_root / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    # Rebuild only this script's own generated files; leave source assets untouched.
    for old_file in images_dir.glob("V_DRONE_*.jpg"):
        old_file.unlink()
    for old_file in labels_dir.glob("V_DRONE_*.txt"):
        old_file.unlink()
    videos = sorted(source_root.glob("V_DRONE_*.mp4"))
    if not videos:
        raise SystemExit(f"No V_DRONE_*.mp4 videos found in {source_root}")

    manifest_path = output_root / "frame_manifest.csv"
    audit = {
        "upstream": "DroneDetectionThesis/Drone-detection-dataset",
        "upstream_path": "Data/Video_V",
        "license": "CC0-1.0 (upstream LICENSE is kept beside the raw files)",
        "class_map": {"0": "drone"},
        "split_policy": "all imported sequences are train-only; no validation or test",
        "sampling_stride": args.stride,
        "frame_index_base": 0,
        "ground_truth_row_base": 1,
        "matlab_coordinate_adjustment": "subtract 1 from x and y; preserve width and height",
        "resize_or_crop": "none during extraction; native source pixels retained",
        "color": "OpenCV BGR decoded and saved as JPEG; YOLO loader handles RGB conversion",
        "sequences": [],
        "images_written": 0,
        "positive_frames_written": 0,
        "empty_frames_written": 0,
        "invalid_boxes": [],
    }

    with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
        fields = [
            "sequence", "frame_index_0based", "gt_row_1based", "timestamp_ms",
            "source_width", "source_height", "source_fps", "label_state",
            "x", "y", "width", "height", "yolo_class", "yolo_x_center",
            "yolo_y_center", "yolo_width", "yolo_height", "image_path", "label_path",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for video_path in videos:
            label_path = source_root / f"{video_path.stem}_LABELS.mat"
            if not label_path.exists():
                raise SystemExit(f"Missing label pair: {label_path}")
            gt = load_groundtruth(label_path)
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise SystemExit(f"Could not open video: {video_path}")
            declared_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if len(gt) != declared_frames + 1 or gt[0] is not None:
                cap.release()
                raise SystemExit(
                    f"GT alignment convention failed for {video_path.name}: "
                    f"video_frames={declared_frames}, gt_rows={len(gt)}, gt[0]={gt[0]}"
                )

            visible_count = sum(box is not None for box in gt[1:])

            seq_stats = {
                "video": video_path.name,
                "label_file": label_path.name,
                "frame_count": declared_frames,
                "gt_rows_including_sentinel": len(gt),
                "width": width,
                "height": height,
                "fps": fps,
                "visible_frames": 0,
                "absent_frames": 0,
                "sampled_frames": 0,
            }
            if visible_count == 0:
                seq_stats["absent_frames"] = declared_frames
                seq_stats["skipped_reason"] = "all ground-truth rows are empty; quarantined from training"
                cap.release()
                audit["sequences"].append(seq_stats)
                continue
            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != width or frame.shape[0] != height:
                    cap.release()
                    raise SystemExit(f"Frame dimensions changed in {video_path.name} at {frame_index}")
                # Upstream MATLAB labels start at frame 1; row 0 is an absent sentinel.
                box = gt[frame_index + 1]
                if box is not None:
                    seq_stats["visible_frames"] += 1
                else:
                    seq_stats["absent_frames"] += 1

                if frame_index % args.stride == 0:
                    stem = f"{video_path.stem}_f{frame_index:06d}"
                    image_out = images_dir / f"{stem}.jpg"
                    label_out = labels_dir / f"{stem}.txt"
                    yolo_values = None
                    row_state = "absent"
                    # Create an empty label for a truly absent target frame.
                    if box is not None:
                        x, y, bw, bh = map(float, box)
                        # MATLAB pixel coordinates are one-based; YOLO image coordinates are zero-based.
                        x -= 1.0
                        y -= 1.0
                        x2, y2 = x + bw, y + bh
                        x1c, y1c = max(0.0, x), max(0.0, y)
                        x2c, y2c = min(float(width), x2), min(float(height), y2)
                        cw, ch = x2c - x1c, y2c - y1c
                        if cw <= 0 or ch <= 0:
                            audit["invalid_boxes"].append({
                                "sequence": video_path.name, "frame_index": frame_index,
                                "bbox": [x, y, bw, bh],
                            })
                            row_state = "invalid"
                        else:
                            xc, yc = (x1c + x2c) / 2, (y1c + y2c) / 2
                            yolo_values = (xc / width, yc / height, cw / width, ch / height)
                            row_state = "visible"
                    cv2.imwrite(str(image_out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if yolo_values is None:
                        label_out.write_text("", encoding="utf-8")
                    else:
                        label_out.write_text(
                            "0 " + " ".join(f"{v:.8f}" for v in yolo_values) + "\n",
                            encoding="utf-8",
                        )
                    writer.writerow({
                        "sequence": video_path.stem,
                        "frame_index_0based": frame_index,
                        "gt_row_1based": frame_index + 1,
                        "timestamp_ms": round(frame_index * 1000.0 / fps, 3) if fps > 0 else "",
                        "source_width": width,
                        "source_height": height,
                        "source_fps": fps,
                        "label_state": row_state,
                        "x": "" if box is None else box[0],
                        "y": "" if box is None else box[1],
                        "width": "" if box is None else box[2],
                        "height": "" if box is None else box[3],
                        "yolo_class": "0" if yolo_values is not None else "",
                        "yolo_x_center": "" if yolo_values is None else yolo_values[0],
                        "yolo_y_center": "" if yolo_values is None else yolo_values[1],
                        "yolo_width": "" if yolo_values is None else yolo_values[2],
                        "yolo_height": "" if yolo_values is None else yolo_values[3],
                        "image_path": str(image_out.relative_to(output_root)).replace("\\", "/"),
                        "label_path": str(label_out.relative_to(output_root)).replace("\\", "/"),
                    })
                    seq_stats["sampled_frames"] += 1
                    audit["images_written"] += 1
                    if yolo_values is None:
                        audit["empty_frames_written"] += 1
                    else:
                        audit["positive_frames_written"] += 1
                frame_index += 1

            cap.release()
            if frame_index != declared_frames:
                raise SystemExit(
                    f"Decoded {frame_index} frames but metadata declares {declared_frames}: {video_path.name}"
                )
            audit["sequences"].append(seq_stats)

    audit_path = output_root / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    included_sequences = sum("skipped_reason" not in sequence for sequence in audit["sequences"])
    excluded_sequences = [sequence for sequence in audit["sequences"] if "skipped_reason" in sequence]
    excluded_note = "; ".join(
        f"`{sequence['video']}` excluded because {sequence['skipped_reason']}"
        for sequence in excluded_sequences
    ) or "none"
    (output_root / "README.md").write_text(
        "# External drone-video training candidate\n\n"
        "Source: [DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), "
        "visible-light `V_DRONE` sequences. Upstream license: CC0-1.0; upstream license and README are preserved in the raw folder.\n\n"
        f"Downloaded {len(videos)} video/label pairs; {included_sequences} sequences were converted to "
        f"{audit['images_written']} train images at stride {args.stride}. Quarantined: {excluded_note}.\n\n"
        "Only drone-class clips were imported. All converted clips are train-only; this dataset has no validation/test split. "
        "Do not evaluate a model on these clips after training on them. The separate project video-disjoint test set remains untouched.\n\n"
        "Original video frames are decoded in order at native resolution and stored as JPEG (quality 95); no resize or crop is applied. "
        "Ground truth is aligned as video frame index `i` (zero-based) to MATLAB GT row `i+1`; row 0 is an empty sentinel. "
        "MATLAB x/y are converted from one-based pixels by subtracting 1; width/height are retained, then boxes are normalized by each source frame's own width/height.\n\n"
        f"Sampling stride: {args.stride}. See `frame_manifest.csv` for per-frame source and converted coordinates, and `audit.json` for video metadata/counts. "
        "The model's training resize/tiling pipeline should still be applied at train time; extracted originals are not pre-resized.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_root": str(output_root), "images_written": audit["images_written"], "audit": str(audit_path)}, indent=2))


if __name__ == "__main__":
    main()
