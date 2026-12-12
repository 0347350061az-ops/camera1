# Drone datasets and long-term recovery

## Current detector target: YOLO26n

Camera recovery now prefers a project-trained **YOLO26n** checkpoint together with
**SAMURAI Tiny** for temporal tracking. Start from official `yolo26n.pt`, fine-tune on
the prepared DUT Anti-UAV detection data, and save to
`data/models/yolo26n-drone-detector-dut-kaggle.pt`:

```powershell
.\.venv\Scripts\python.exe scripts\train_drone_detector.py --epochs 10 --batch 4 --image-size 640
```

The fine-tune is complete. Its best checkpoint reached precision `0.92566`, recall `0.74809`,
mAP50 `0.81892`, and mAP50-95 `0.47329` on the 2,600-image validation split (best epoch 8).
The app automatically selects it; it falls back to the prior YOLO11 checkpoint only if this
file is missing. When the user draws a selection, a YOLO detection centered inside that region
refines the initial box passed to SAMURAI; the manual prompt remains the fallback. SAMURAI is
built on SAM2, so SAM2 remains a required implementation dependency for the requested tracker.

## Sources and fit

- [Drone Dataset (UAV), Kaggle](https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav): about 1,359 labeled still images, exported as YOLO and Pascal VOC. The dataset author describes it as academic/competition use; check the current Kaggle dataset license before redistribution or other use. The images broaden detector appearance examples, but still images do not teach when a target disappears and returns in video.
- [Anti-UAV, official repository](https://github.com/ZhaoJ9014/Anti-UAV): video tracking benchmark with RGB and thermal sequences, bounding boxes and target visibility state. The repository recommends Anti-UAV300 for RGB. Its README marks the code MIT; dataset files are distributed separately, so check the dataset terms before using or redistributing them.

The Anti-UAV approach that fits this project is long-term tracking: keep the manually selected target identity, distinguish visible from temporarily missing, search again after loss, and verify a re-detection over time. This project uses its existing SAM object tracker and appearance memory, then proposes drone detections only during recovery. Far-away proposals are now allowed into identity verification, where appearance and multi-frame confirmation guard against switching targets. The user’s selection remains the identity anchor.

## Add the Kaggle images

The extracted Kaggle archive is at `data/datasets/drone-dataset-uav/`. Its `dataset_xml_format/` folder stores each image and its VOC XML side by side; the archive also contains YOLO copies. The preparation script reads the VOC pairs once to avoid duplicating images.

Kaggle download requires an account/API token. Install the Kaggle CLI in this project environment and configure the token locally (do not commit or share it):

```powershell
.\.venv\Scripts\python.exe -m pip install kaggle
kaggle datasets download -d dasmehdixtr/drone-dataset-uav -p data/datasets/drone-dataset-uav --unzip
```

Prepare the merged training set and fine-tune the existing detector:

```powershell
.\.venv\Scripts\python.exe scripts\train_drone_detector.py --prepare-only --kaggle-root data\datasets\drone-dataset-uav
.\.venv\Scripts\python.exe scripts\train_drone_detector.py --kaggle-root data\datasets\drone-dataset-uav
```

The Kaggle images are added to training; validation remains the separate DUT Anti-UAV validation split. This lets the validation set retain video-like UAV examples rather than mixing neighboring still-image samples across train and validation. Training continues from `data/models/yolov11s-drone-detector-dut.pt` when available and writes a separate checkpoint to `data/models/yolov11s-drone-detector-dut-kaggle.pt`; it does not overwrite the existing checkpoint.

Fine-tune run `dut_kaggle_ft_yolo11s_20261203` completed 10 epochs. On held-out DUT test, the Kaggle checkpoint measured AP50 0.8549; the prior DUT checkpoint measured 0.8672. At confidence 0.25, the Kaggle checkpoint had precision 43.6%, recall 91.5%, F1 0.591; the prior checkpoint had 45.7%, 92.4%, F1 0.612. The user reported better recovery on `video drone/14.avi` with the Kaggle checkpoint, so it is the runtime default for drone recovery. The DUT checkpoint remains available with `--drone-weights data/models/yolov11s-drone-detector-dut.pt`.

On 2026-12-03 the Kaggle checkpoint was fine-tuned for 10 more epochs from its own weights at learning rate `0.00005`, with AMP disabled so the run did not need to download Ultralytics' optional AMP-check model. Best validation mAP50-95 was `0.57100` (epoch 5), compared with `0.57056` for the preceding run; precision was `0.96043` vs `0.95480`, recall `0.85992` vs `0.86145`, and mAP50 `0.90840` vs `0.90961`. The gains are small, so the previous checkpoint was saved as `data/models/yolov11s-drone-detector-dut-kaggle-before-continue.pt`; the new best checkpoint is now at the usual runtime path `data/models/yolov11s-drone-detector-dut-kaggle.pt`. The run output and epoch metrics are in `runs/drone/dut_kaggle_continue_b_20261203/`.

## Anti-UAV video data

The official Anti-UAV README links to separate RGB/IR archives (Anti-UAV300 has RGB and IR; Anti-UAV410/600 are IR-only). They are not included here: the links are hosted externally, the files are large, and the README does not grant the dataset the code repository’s MIT license. The current application consumes ordinary RGB video and does not train on thermal data. The existing DUT Anti-UAV video/tracking dataset is already present under `data/datasets/dut-anti-uav/`.

## External visible drone-video supplement (2026-12-05)

Twenty `V_DRONE` video/ground-truth pairs were downloaded from [DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), which identifies its repository as CC0-1.0. Original files and upstream license are preserved under `data/datasets/external_drone_thesis_cc0/`; SHA-256 hashes and source links are in `source_manifest.json`.

The converter `scripts/prepare_external_mcos_drone.py` decodes the MATLAB MCOS labels with `mcos-decoder`, checks that GT contains a leading empty sentinel and one more row than the video has frames, then aligns zero-based video frame `i` to GT row `i+1`. It converts one-based MATLAB x/y to zero-based image coordinates, retains width/height, and normalizes against each frame's original 640x512 size. Frames stay at native size; no offline resize or crop is done. It samples every third frame and writes class `0: drone` labels.

One sequence, `V_DRONE_106`, has empty ground truth on all 304 frames and is quarantined from training. The other 19 sequences produced 1,987 positive train images. Their median source box is about 35x27 px; these add small-target examples, but they have no explicit negative samples and should not be expected to improve precision without validation. Start/middle/end overlays are in `data/datasets/external_drone_thesis_cc0_yolo/preview/`.

The combined candidate config `data/datasets/external_drone_thesis_cc0_yolo/dataset_plus_existing.yaml` adds these images only to the existing video-disjoint train split; its DUT validation and test paths remain unchanged. A fine-tune was started from the cycle-2 best checkpoint at 960 px, batch 2 and lr `1e-5`, then stopped during epoch 1 because the full 12-epoch run was projected to take about eight hours. No new checkpoint was produced; the existing cycle-2 best remains the model to compare against. See the interrupted run directory under `runs/drone/dut_yolo26n_video_fullframes960_cc0plus_5seq_20261205/`.
