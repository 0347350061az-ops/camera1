"""Run the project drone detector/lock on one video and save a reviewable output."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from drone_detection import DroneDetector, SingleDroneLock


ROOT = Path(__file__).resolve().parents[1]


def parse_bbox(value):
    if value is None:
        return None
    parts = [float(item.strip()) for item in value.split(',')]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise argparse.ArgumentTypeError('bbox must be x,y,width,height with positive width and height')
    x, y, width, height = parts
    return [x, y, x + width, y + height]


 A   ,/d
 5210.10f paint(frame, raw, tracked, frame_index, timestamp, fps, latency_ms):
    view-645
    VFSaesaoiuyp[=]89 = frame.copy()
    # Only draw the user-selected target lock. Other raw YOLO detections are
    # logged to CSV for diagnosis, but must not look like tracked targets.
    for item in tracked:
        x1, y1, x2, y2 = [int(round(value)) for value in item['box']]
        predicted = bool(item.get('predicted'))
        provisional = bool(item.get('provisional'))
        color = (0, 165, 255) if predicted or provisional else (0, 255, 0)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        missed = int(item.get('missed_frames', 0))
        source = 'SAMURAI' if item.get('samurai') else 'YOLO'
        label = (f'drone checking' if provisional else
                 f'drone predicted {missed}/3' if predicted else
                 f"drone {source} {item.get('score', 0):.2f}")
        cv2.putText(view, label,
                    (x1, max(28, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    .7, color, 2, cv2.LINE_AA)
    cv2.putText(view, f'frame {frame_index}  t={timestamp:.3f}s', (18, 32),
                cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(view, f'processing {fps:.1f} FPS  latency {latency_ms:.1f} ms', (18, 62),
                cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def compose_1080p(full_view, source_frame, tracked_item, width=1920, height=1080):
    """Keep source aspect ratio and add a zoom pane centered on the locked target."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    source_h, source_w = full_view.shape[:2]
    scale = min(width / source_w, height / source_h)
    fitted_w = max(1, int(round(source_w * scale)))
    fitted_h = max(1, int(round(source_h * scale)))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    fitted = cv2.resize(full_view, (fitted_w, fitted_h), interpolation=interpolation)
    canvas[:fitted_h, :fitted_w] = fitted

    panel_w, panel_h = 570, 321
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    source_h, source_w = source_frame.shape[:2]
    if tracked_item:
        box = tracked_item['box']
        side = max(box[2] - box[0], box[3] - box[1], 1.)
        max_crop_w = min(source_w, int(source_h * panel_w / panel_h))
        crop_w = min(max_crop_w, max(min(320, max_crop_w), int(side * 6)))
        crop_h = min(source_h, max(1, int(round(crop_w * panel_h / panel_w))))
        crop_w = min(source_w, max(1, int(round(crop_h * panel_w / panel_h))))
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        left = int(round(max(0, min(source_w - crop_w, center_x - crop_w / 2))))
        top = int(round(max(0, min(source_h - crop_h, center_y - crop_h / 2))))
        crop = source_frame[top:top + crop_h, left:left + crop_w]
        panel = cv2.resize(crop, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
        sx, sy = panel_w / crop_w, panel_h / crop_h
        x1, y1, x2, y2 = [int(round(v)) for v in
                           ((box[0] - left) * sx, (box[1] - top) * sy,
                            (box[2] - left) * sx, (box[3] - top) * sy)]
        predicted = bool(tracked_item.get('predicted'))
        provisional = bool(tracked_item.get('provisional'))
        color = (0, 165, 255) if predicted or provisional else (0, 255, 0)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        missed = int(tracked_item.get('missed_frames', 0))
        label = ('CHECKING' if provisional else
                 f'PREDICTED {missed}/3' if predicted else
                 f"TRACKED {tracked_item.get('score', 0):.2f}")
        cv2.putText(panel, label,
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
    else:
        cv2.putText(panel, 'TARGET LOST', (18, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (0, 0, 255), 2, cv2.LINE_AA)
    x0, y0 = width - panel_w, height - panel_h
    canvas[y0:y0 + panel_h, x0:x0 + panel_w] = panel
    cv2.rectangle(canvas, (x0, y0), (width - 1, height - 1), (255, 255, 255), 2)
    cv2.putText(canvas, 'FOLLOW VIEW', (x0 + 12, y0 + panel_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='input video path; source remains unchanged')
    parser.add_argument('--output', type=Path, help='output overlay video (default: runs/video_trials/<stem>_tracked.mp4)')
    parser.add_argument('--csv', type=Path, help='per-frame results (default: beside output video)')
    parser.add_argument('--weights', type=Path, default=None,
                        help='YOLO checkpoint; defaults to the project drone detector')
    parser.add_argument('--confidence', type=float, default=.12)
    parser.add_argument('--size', type=int, default=960,
                        help='YOLO inference size; use the same value as the evaluation run')
    parser.add_argument('--tile-size', type=int, default=None,
                        help='overlapping crop size; defaults to DroneDetector camera behavior')
    parser.add_argument('--tracker-max-misses', type=int, default=20,
                        help='frames to retain the selected target identity through detector misses')
    parser.add_argument('--tracker-backend', choices=('samurai', 'single'), default='samurai',
                        help='samurai combines SAMURAI temporal masks with the YOLO identity lock; single uses YOLO lock only')
    parser.add_argument('--samurai-checkpoint', type=Path,
                        default=ROOT / 'sam2/checkpoints/sam2.1_hiera_tiny.pt')
    parser.add_argument('--samurai-size', type=int, choices=(512, 1024), default=512)
    parser.add_argument('--samurai-memory', type=int, default=24)
    parser.add_argument('--samurai-min-iou', type=float, default=.35,
                        help='SAM mask acceptance threshold; reduced for small/partly occluded drones, with the identity lock providing an outer gate')
    parser.add_argument('--samurai-max-gap', type=float, default=1.0)
    parser.add_argument('--samurai-precision', choices=('fp16', 'bf16'), default='bf16')
    parser.add_argument('--init-bbox', type=parse_bbox,
                        help='optional first-frame target box x,y,width,height in original pixels')
    parser.add_argument('--max-frames', type=int, default=None, help='optional frame cap for a short run')
    parser.add_argument('--no-display', action='store_true',
                        help='run without opening ROI-selection or live-output windows')
    parser.add_argument('--no-hold', action='store_true',
                        help='close the output window automatically when the video ends')
    parser.add_argument('--native-output', action='store_true',
                        help='write at the source resolution instead of a 1920x1080 follow view')
    args = parser.parse_args()
    if args.tracker_max_misses < 1:
        parser.error('--tracker-max-misses must be positive')

    source = args.source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output = args.output or ROOT / 'runs/video_trials' / f'{source.stem}_tracked.mp4'
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or output.with_suffix('.csv')
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source), cv2.CAP_ANY)
    if not capture.isOpened():
        raise RuntimeError(f'Could not open input video: {source}')
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    detector = DroneDetector(args.weights, args.confidence, args.size, args.tile_size)
    tracker = SingleDroneLock(max_misses=args.tracker_max_misses)
    samurai = None
    if args.tracker_backend == 'samurai':
        checkpoint = args.samurai_checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f'SAMURAI checkpoint missing: {checkpoint}')
        from samurai_camera_tracker import SamuraiCameraTracker
        samurai = SamuraiCameraTracker(
            checkpoint=checkpoint,
            image_size=args.samurai_size,
            memory=args.samurai_memory,
            min_iou=args.samurai_min_iou,
            max_gap=args.samurai_max_gap,
            cuda_graph=True,
            amp_dtype=args.samurai_precision,
        )
        samurai.warmup()
    writer = None
    rows = []
    latencies = []
    effective_tile_size = None
    frame_index = 0
    last_timestamp = -1.
    last_tracking_timestamp = None
    samurai_disagreements = 0
    started = time.perf_counter()
    stop_requested = False
    first_frame = None
    if not args.no_display:
        ok, first_frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f'No frames decoded from {source}')
        if args.init_bbox is None:
            selection_window = 'Select drone in input video'
            cv2.namedWindow(selection_window, cv2.WINDOW_NORMAL)
            cv2.imshow(selection_window, first_frame)
            cv2.waitKey(1)
            roi = cv2.selectROI(selection_window, first_frame, showCrosshair=True,
                                fromCenter=False)
            cv2.destroyWindow(selection_window)
            x, y, roi_width, roi_height = [int(value) for value in roi]
            if roi_width <= 0 or roi_height <= 0:
                capture.release()
                cv2.destroyAllWindows()
                raise RuntimeError('No drone region selected. Draw a box and press Enter/Space.')
            args.init_bbox = [float(x), float(y), float(x + roi_width),
                              float(y + roi_height)]
        cv2.namedWindow('Drone tracking output', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Drone tracking output', 1280, 720)
    try:
        while args.max_frames is None or frame_index < args.max_frames:
            frame_started = time.perf_counter()
            if frame_index == 0 and first_frame is not None:
                frame = first_frame
                ok = True
            else:
                ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            timestamp = position_ms / 1000. if math.isfinite(position_ms) and position_ms >= 0 else -1.
            if frame_index == 0 or timestamp <= last_timestamp:
                timestamp = frame_index / source_fps
            last_timestamp = timestamp
            if frame_index == 0 and args.init_bbox is not None:
                tracker.select(args.init_bbox, frame)

            raw = detector.detect(frame, search_box=tracker.search_box(timestamp, frame))
            detector_ms = float(detector.last_ms)
            identity = tracker.update(raw, timestamp, frame)
            tracked = identity
            samurai_result = None
            samurai_reinitialized = False
            if samurai is not None:
                dt = (1. / source_fps if last_tracking_timestamp is None else
                      max(.001, min(1., timestamp-last_tracking_timestamp)))
                trusted_box = next((item for item in identity
                                    if item.get('locked') and not item.get('predicted')
                                    and not item.get('verifying')), None)
                prompt_box = None
                samurai_prompt_source = None
                needs_prompt = (samurai.tracker.index == 0 or samurai.tracker.lost)
                if frame_index == 0 and args.init_bbox is not None:
                    prompt_box = list(args.init_bbox)
                    samurai_prompt_source = 'manual_roi'
                elif needs_prompt and trusted_box is not None:
                    # Reinitialize only from a detector observation already
                    # accepted by SingleDroneLock's identity/appearance gates.
                    prompt_box = list(trusted_box['box'])
                    samurai_reinitialized = True
                    samurai_prompt_source = 'confirmed_single_lock'
                elif (needs_prompt and tracker.locked and tracker.candidate_pending_box is not None
                      and tracker.candidate_pending_score >= args.confidence
                      and tracker.misses <= tracker.max_misses):
                    # A motion/appearance-gated YOLO candidate can prompt SAM
                    # while SingleDroneLock waits for the next observation.
                    # It is provisional: SAM must return a nearby valid mask,
                    # and the YOLO identity lock still requires confirmation.
                    prompt_box = list(tracker.candidate_pending_box)
                    samurai_reinitialized = True
                    samurai_prompt_source = 'single_lock_provisional_candidate'
                elif (needs_prompt and tracker.locked and tracker.box is not None
                      and tracker.misses <= tracker.max_misses):
                    # If YOLO has no fresh candidate, let the motion-predicted
                    # lock seed a SAM retry. This is bounded by max_misses and
                    # still passes the box through the same spatial/size gate.
                    prompt_box = tracker.search_box(timestamp, frame)
                    samurai_reinitialized = True
                    samurai_prompt_source = 'single_lock_motion_prediction'
                samurai_result = samurai.step(
                    frame, timestamp, box=prompt_box,
                    support_boxes=identity, detector_seq=frame_index)
                if (not samurai_result.get('valid') and prompt_box is None
                        and tracker.locked and tracker.candidate_pending_box is not None
                        and tracker.candidate_pending_score >= args.confidence
                        and tracker.misses <= tracker.max_misses):
                    # If SAM rejects its current mask on the same frame that
                    # SingleDroneLock finds a motion/appearance-gated candidate,
                    # let SAM verify that candidate immediately instead of
                    # waiting for a second detector hit that may never arrive.
                    prompt_box = list(tracker.candidate_pending_box)
                    samurai.reset()
                    samurai_result = samurai.step(
                        frame, timestamp, box=prompt_box,
                        support_boxes=identity, detector_seq=frame_index)
                    samurai_reinitialized = True
                    samurai_prompt_source = 'single_lock_provisional_candidate'
                expected_detector_box = (list(trusted_box['box']) if trusted_box is not None else
                                         list(tracker.candidate_pending_box)
                                         if tracker.candidate_pending_box is not None
                                         and tracker.candidate_pending_score >= args.confidence else None)
                if (samurai_result.get('valid') and samurai_result.get('box') is not None
                        and expected_detector_box is not None):
                    sam_box_check = samurai_result['box']
                    expected_scale = max(expected_detector_box[2]-expected_detector_box[0],
                                         expected_detector_box[3]-expected_detector_box[1], 1.)
                    expected_center = ((expected_detector_box[0]+expected_detector_box[2])/2,
                                       (expected_detector_box[1]+expected_detector_box[3])/2)
                    sam_center_check = ((sam_box_check[0]+sam_box_check[2])/2,
                                        (sam_box_check[1]+sam_box_check[3])/2)
                    expected_distance = ((sam_center_check[0]-expected_center[0])**2
                                         +(sam_center_check[1]-expected_center[1])**2)**.5
                    overlap = DroneDetector._iou(sam_box_check, expected_detector_box)
                    if (overlap < .15
                            and expected_distance > max(10., .35*expected_scale)):
                        # SAM can produce a confident mask on nearby foliage.
                        # Re-prompt from a detector box already accepted by
                        # SingleDroneLock before allowing that mask to move
                        # the target anchor.
                        samurai.reset()
                        samurai_result = samurai.step(
                            frame, timestamp, box=expected_detector_box,
                            support_boxes=identity, detector_seq=frame_index)
                        samurai_reinitialized = True
                        samurai_prompt_source = ('confirmed_single_lock'
                                                 if trusted_box is not None else
                                                 'single_lock_provisional_candidate')
                sam_box = samurai_result.get('box') if samurai_result.get('valid') else None
                provisional_candidate = (
                    tracker.candidate_pending_box
                    if tracker.candidate_pending_box is not None
                    and tracker.candidate_pending_score >= args.confidence else None)
                identity_box = (list(trusted_box['box']) if trusted_box is not None else
                                list(provisional_candidate) if provisional_candidate is not None else
                                tracker.box)
                accepted_sam_box = None
                if sam_box is not None and identity_box is not None:
                    sam_center = ((sam_box[0]+sam_box[2])/2,
                                  (sam_box[1]+sam_box[3])/2)
                    anchor_center = ((identity_box[0]+identity_box[2])/2,
                                     (identity_box[1]+identity_box[3])/2)
                    anchor_scale = max(identity_box[2]-identity_box[0],
                                       identity_box[3]-identity_box[1], 1.)
                    anchor_area = max((identity_box[2]-identity_box[0])
                                      * (identity_box[3]-identity_box[1]), 1.)
                    distance = ((sam_center[0]-anchor_center[0])**2
                                +(sam_center[1]-anchor_center[1])**2)**.5
                    gate = max(48., min(240., 1.5*anchor_scale + 1200.*dt))
                    sam_scale = max(sam_box[2]-sam_box[0], sam_box[3]-sam_box[1], 1.)
                    scale_ratio = sam_scale / anchor_scale
                    sam_area_ratio = max((sam_box[2]-sam_box[0])
                                         * (sam_box[3]-sam_box[1]), 1.) / anchor_area
                    detector_mask_matches = True
                    if expected_detector_box is not None:
                        expected_scale = max(expected_detector_box[2]-expected_detector_box[0],
                                             expected_detector_box[3]-expected_detector_box[1], 1.)
                        detector_mask_matches = (
                            DroneDetector._iou(sam_box, expected_detector_box) >= .15
                            or distance <= max(10., .35*expected_scale))
                    sam_appearance = tracker._appearance(frame, sam_box)
                    appearance_similarities = [
                        tracker._appearance_similarity(reference, sam_appearance)
                        for reference in (tracker.appearance, tracker.identity_appearance)
                    ]
                    appearance_similarity = max(
                        (value for value in appearance_similarities if value is not None),
                        default=None)
                    appearance_conflict = (
                        appearance_similarity is not None
                        and appearance_similarity < .10
                        and distance > max(24., .5*anchor_scale))
                    # SAM may bridge several detector misses while the
                    # SingleDroneLock identity is still alive. Do not equate
                    # a missing YOLO box with a fully occluded target: the
                    # drone can remain visible against foliage or branches.
                    identity_lock_active = (
                        tracker.locked and tracker.box is not None
                        and tracker.misses <= tracker.max_misses)
                    gap_appearance_ok = trusted_box is not None or identity_lock_active
                    if (gap_appearance_ok and distance <= gate
                            and .12 <= scale_ratio <= 3.
                            and .20 <= sam_area_ratio <= 3.5
                            and detector_mask_matches
                            and not appearance_conflict):
                        # Let the mask refine the detector box, while retaining
                        # the identity lock as a spatial anchor.
                        accepted_sam_box = [
                            .70*float(sam_box[i]) + .30*float(identity_box[i])
                            for i in range(4)]
                        accepted_sam_box = tracker.sync_from_sam(
                            accepted_sam_box, timestamp, frame,
                            confirm_detection=(trusted_box is not None
                                               or provisional_candidate is not None))
                        samurai_disagreements = 0
                    else:
                        samurai_disagreements += 1
                elif sam_box is not None and identity_box is None:
                    if trusted_box is not None:
                        accepted_sam_box = list(sam_box)
                        samurai_disagreements = 0

                if accepted_sam_box is not None:
                    tracked = [dict(
                        box=accepted_sam_box,
                        score=float(samurai_result.get('iou') or 0.),
                        track_id=1, locked=True, samurai=True,
                        provisional=trusted_box is None,
                        mask=samurai_result.get('mask'),
                        detector_supported=bool(identity),
                    )]
                elif trusted_box is not None:
                    # When SAM drifts or rejects its mask, show only the
                    # independently identity-checked YOLO result.
                    tracked = [dict(trusted_box, samurai_fallback=True)]
                elif (tracker.candidate_pending_box is not None
                      and tracker.candidate_pending_score >= args.confidence
                      and tracker.locked and tracker.misses <= tracker.max_misses):
                    # Show the single-lock-gated observation as provisional
                    # when SAM cannot segment this frame; do not drop a visible
                    # hard-background target while waiting for confirmation.
                    tracked = [dict(
                        box=list(tracker.candidate_pending_box),
                        score=tracker.candidate_pending_score,
                        track_id=1, locked=False, provisional=True,
                        detector_supported=True,
                    )]
                else:
                    tracked = ([] if tracker.misses >= 3 else identity)

                if (samurai_disagreements >= 2 and trusted_box is not None
                        and not samurai_reinitialized):
                    # Persistent SAM/identity disagreement: reset temporal
                    # memory from the same confirmed target, never a raw YOLO
                    # candidate. This prevents a bad mask from poisoning the
                    # next several seconds of tracking.
                    samurai.reset()
                    samurai_result = samurai.step(
                        frame, timestamp, box=list(trusted_box['box']),
                        support_boxes=identity, detector_seq=frame_index)
                    samurai_reinitialized = True
                    samurai_disagreements = 0
                    if samurai_result.get('valid') and samurai_result.get('box') is not None:
                        new_box = samurai_result['box']
                        old_center = ((trusted_box['box'][0]+trusted_box['box'][2])/2,
                                      (trusted_box['box'][1]+trusted_box['box'][3])/2)
                        new_center = ((new_box[0]+new_box[2])/2,
                                      (new_box[1]+new_box[3])/2)
                        scale = max(trusted_box['box'][2]-trusted_box['box'][0],
                                    trusted_box['box'][3]-trusted_box['box'][1], 1.)
                        trusted_area = max((trusted_box['box'][2]-trusted_box['box'][0])
                                           * (trusted_box['box'][3]-trusted_box['box'][1]), 1.)
                        mask_area_ratio = max((new_box[2]-new_box[0])
                                              * (new_box[3]-new_box[1]), 1.) / trusted_area
                        if ((new_center[0]-old_center[0])**2
                                +(new_center[1]-old_center[1])**2)**.5 <= max(48., 1.5*scale) \
                                and .20 <= mask_area_ratio <= 3.5:
                            tracked = [dict(
                                box=[.70*float(new_box[i])+.30*float(trusted_box['box'][i])
                                     for i in range(4)],
                                score=float(samurai_result.get('iou') or 0.),
                                track_id=1, locked=True, samurai=True,
                                mask=samurai_result.get('mask'),
                                detector_supported=True, reinitialized=True,
                            )]
                        else:
                            samurai.reset()
                            tracked = [dict(trusted_box, samurai_fallback=True)]
                last_tracking_timestamp = timestamp
            latency_ms = (time.perf_counter() - frame_started) * 1000.
            latencies.append(latency_ms)
            processing_fps = 1000. / max(latency_ms, 1e-9)
            view = paint(frame, raw, tracked, frame_index, timestamp,
                         processing_fps, latency_ms)
            tracked_item = tracked[0] if tracked else None
            output_view = (view if args.native_output else
                           compose_1080p(view, frame, tracked_item))
            if writer is None:
                output_height, output_width = output_view.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                         source_fps, (output_width, output_height))
                if not writer.isOpened():
                    raise RuntimeError(f'Could not create output video: {output}')
                effective_tile_size = min(max(height, width), args.tile_size or
                                          max(args.size, min(800, max(height, width))))
            writer.write(output_view)
            if not args.no_display:
                cv2.imshow('Drone tracking output', output_view)
                key = cv2.waitKey(1) & 0xFF
                stop_requested = key in (ord('q'), 27)
            rows.append({
                'frame_index': frame_index,
                'timestamp_sec': round(timestamp, 6),
                'source_width': width,
                'source_height': height,
                'detector_ms': round(detector_ms, 3),
                'processing_ms': round(latency_ms, 3),
                'raw_boxes_xyxy_conf': json.dumps(
                    [{'box': [round(v, 3) for v in item['box']],
                      'confidence': round(float(item['score']), 6),
                      'track_id': item.get('track_id')} for item in raw],
                    separators=(',', ':')),
                'tracked_box_xyxy': json.dumps(
                    [round(v, 3) for v in tracked_item['box']] if tracked_item else None),
                'tracked_confidence': round(float(tracked_item.get('score', 0)), 6) if tracked_item else '',
                'tracked_predicted': bool(tracked_item.get('predicted')) if tracked_item else False,
                'tracked_missed_frames': int(tracked_item.get('missed_frames', 0)) if tracked_item else '',
                'tracked_reacquired': bool(tracked_item.get('reacquired')) if tracked_item else False,
                'tracker_source': ('samurai' if tracked_item and tracked_item.get('samurai')
                                   else 'yolo_lock' if tracked_item else 'lost'),
                'samurai_state': samurai_result.get('state') if samurai_result else '',
                'samurai_iou': (round(float(samurai_result.get('iou') or 0.), 6)
                                if samurai_result else ''),
                'samurai_reason': samurai_result.get('transition_reason', '') if samurai_result else '',
                'samurai_object_logit': (round(float(samurai_result.get('object_score_logits') or 0.), 6)
                                         if samurai_result else ''),
                'samurai_reinitialized': samurai_reinitialized,
                'samurai_prompt_source': samurai_prompt_source or '',
                'identity_misses': int(tracker.misses),
                'identity_confirmed': bool(trusted_box) if samurai else '',
            })
            frame_index += 1
            if stop_requested:
                break
        if (not args.no_display and not args.no_hold and not stop_requested
                and frame_index > 0):
            # Finalize the MP4 before waiting so it can be opened while the
            # last annotated frame remains visible for review.
            if writer is not None:
                writer.release()
                writer = None
            cv2.putText(output_view, 'Video finished - press any key to close',
                        (18, 94), cv2.FONT_HERSHEY_SIMPLEX, .7,
                        (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow('Drone tracking output', output_view)
            cv2.waitKey(0)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if samurai is not None:
            samurai.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    if frame_index == 0:
        raise RuntimeError(f'No frames decoded from {source}')
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer_csv = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    elapsed = time.perf_counter() - started
    latencies_sorted = sorted(latencies)
    metadata = {
        'source': str(source), 'output_video': str(output), 'per_frame_csv': str(csv_path),
        'frames_written': frame_index, 'declared_source_frames': declared_frames,
        'source_fps': source_fps, 'source_width': rows[0]['source_width'],
        'source_height': rows[0]['source_height'], 'weights': str(detector.weights),
        'output_width': rows[0]['source_width'] if args.native_output else 1920,
        'output_height': rows[0]['source_height'] if args.native_output else 1080,
        'output_follow_view': not args.native_output,
        'initial_roi_xyxy': args.init_bbox,
        'confidence': args.confidence, 'inference_size': args.size,
        'tracker': {'name': ('YOLO+SingleDroneLock+SAMURAI' if samurai is not None
                             else 'SingleDroneLock'),
                    'backend': args.tracker_backend,
                    'max_misses': args.tracker_max_misses,
                    'samurai_checkpoint': str(args.samurai_checkpoint) if samurai else None,
                    'samurai_size': args.samurai_size if samurai else None,
                    'samurai_memory': args.samurai_memory if samurai else None},
        'effective_tile_size': effective_tile_size, 'tile_overlap': .15,
        'coordinate_space': 'original source frame pixels',
        'mean_processing_fps': round(frame_index / max(elapsed, 1e-9), 3),
        'mean_processing_ms': round(sum(latencies) / len(latencies), 3),
        'p95_processing_ms': round(latencies_sorted[min(len(latencies_sorted)-1,
                                                         int(.95 * len(latencies_sorted)))], 3),
        'mean_detector_ms': round(sum(row['detector_ms'] for row in rows) / len(rows), 3),
        'elapsed_seconds': round(elapsed, 3),
    }
    metadata_path = output.with_suffix('.json')
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
