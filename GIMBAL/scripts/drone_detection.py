"""Drone-specific YOLO detector with persistent ByteTrack IDs for live pinning."""
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import json


ROOT = Path(__file__).resolve().parents[1]


def _validation_runtime_selection():
    """Read the latest detector/tracker choice made on video-disjoint val."""
    path = ROOT / 'runs/video_trials/selected_validation_checkpoint.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        return None, None, None

    checkpoint = data.get('checkpoint') or {}
    tracker = data.get('tracker') or {}
    weights = checkpoint.get('Weights', checkpoint.get('weights'))
    max_misses = tracker.get('MaxMisses', tracker.get('max_misses'))
    confidence = data.get('confidence')
    if weights:
        weights = Path(weights)
        if not weights.is_absolute():
            weights = ROOT / weights
        if not weights.is_file():
            weights = None
    try:
        max_misses = int(max_misses) if max_misses is not None else None
        if max_misses is not None and max_misses < 1:
            max_misses = None
    except (TypeError, ValueError):
        max_misses = None
    try:
        confidence = float(confidence) if confidence is not None else None
        if confidence is not None and not 0 < confidence <= 1:
            confidence = None
    except (TypeError, ValueError):
        confidence = None
    return weights, max_misses, confidence


class DroneDetector:
    def __init__(self, weights=None, confidence=.7, image_size=640, tile_size=None):
        from ultralytics import YOLO

        selected_weights, _, selected_confidence = _validation_runtime_selection()
        default_weights = selected_weights or ROOT / 'data/models/yolo26n-drone-detector-dut-kaggle.pt'
        if not default_weights.is_file():
            default_weights = ROOT / 'data/models/yolo26n-drone-detector-dut.pt'
        if not default_weights.is_file():
            # Keep the current application usable until the YOLO26n fine-tune
            # has produced its project-specific checkpoint.
            default_weights = ROOT / 'data/models/yolov11s-drone-detector-dut-kaggle.pt'
        if not default_weights.is_file():
            default_weights = ROOT / 'data/models/yolov11s-drone-detector-dut.pt'
        if not default_weights.is_file():
            default_weights = ROOT / 'data/models/yolov11s-drone-detector.pt'
        self.weights = Path(weights or default_weights)
        if not self.weights.is_absolute():
            self.weights = ROOT / self.weights
        if not self.weights.is_file():
            raise FileNotFoundError(f'Drone detector weights missing: {self.weights}')
        self.model = YOLO(str(self.weights))
        self.confidence = (selected_confidence if confidence is None and selected_confidence is not None
                           else .12 if confidence is None else confidence)
        self.image_size = image_size
        self.tile_size = tile_size
        self.lock = threading.Lock()
        self.last_ms = 0.
        self.next_track_id = 1
        self.tracks = {}
        self.frame_number = 0

    @staticmethod
    def _starts(length, tile, overlap=.15):
        if length <= tile:
            return [0]
        step = max(1, int(tile * (1-overlap)))
        starts = list(range(0, length-tile+1, step))
        if starts[-1] != length-tile:
            starts.append(length-tile)
        return starts

    @staticmethod
    def _iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0., x2-x1) * max(0., y2-y1)
        area_a = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
        area_b = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
        return inter / max(1e-8, area_a+area_b-inter)

    def _assign_ids(self, detections):
        self.frame_number += 1
        pairs = []
        for track_id, old in self.tracks.items():
            for index, item in enumerate(detections):
                box, old_box = item['box'], old['box']
                iou = self._iou(box, old_box)
                old_c = ((old_box[0]+old_box[2])/2, (old_box[1]+old_box[3])/2)
                new_c = ((box[0]+box[2])/2, (box[1]+box[3])/2)
                distance = ((old_c[0]-new_c[0])**2 + (old_c[1]-new_c[1])**2)**.5
                scale = max(box[2]-box[0], box[3]-box[1],
                            old_box[2]-old_box[0], old_box[3]-old_box[1])
                if iou >= .05 or distance <= max(64, 2.5*scale):
                    pairs.append((iou-distance/max(256., 4*scale), track_id, index))
        used_tracks, used_detections = set(), set()
        for _, track_id, index in sorted(pairs, reverse=True):
            if track_id in used_tracks or index in used_detections:
                continue
            detections[index]['track_id'] = track_id
            self.tracks[track_id] = {'box': detections[index]['box'], 'seen': self.frame_number}
            used_tracks.add(track_id)
            used_detections.add(index)
        for index, item in enumerate(detections):
            if index not in used_detections:
                track_id = self.next_track_id
                self.next_track_id += 1
                item['track_id'] = track_id
                self.tracks[track_id] = {'box': item['box'], 'seen': self.frame_number}
        self.tracks = {key: value for key, value in self.tracks.items()
                       if self.frame_number-value['seen'] <= 12}
        return detections

    def detect(self, frame, search_box=None):
        """Detect on full-frame tiles and, when needed, a high-resolution lock crop."""
        with self.lock:
            tick = time.perf_counter()
            h, w = frame.shape[:2]
            # Two overlapping wide crops retain small-drone detail while
            # avoiding the stale detections caused by four 640px tiles.
            def infer(image, imgsz=None, confidence=None):
                image_h, image_w = image.shape[:2]
                tile = min(max(image_h, image_w), self.tile_size or
                           max(self.image_size, min(800, max(image_h, image_w))))
                crops, offsets = [], []
                for y in self._starts(image_h, tile):
                    for x in self._starts(image_w, tile):
                        x2, y2 = min(image_w, x+tile), min(image_h, y+tile)
                        crops.append(image[y:y2, x:x2])
                        offsets.append((x, y))
                results = self.model.predict(crops, classes=[0], conf=self.confidence if confidence is None else confidence,
                                             imgsz=self.image_size if imgsz is None else imgsz,
                                             max_det=30, verbose=False)
                found = []
                for result, (offset_x, offset_y) in zip(results, offsets):
                    for box, score in zip(result.boxes.xyxy.cpu().numpy().tolist(),
                                          result.boxes.conf.cpu().numpy().tolist()):
                        found.append(dict(box=[box[0]+offset_x, box[1]+offset_y,
                                               box[2]+offset_x, box[3]+offset_y],
                                          score=float(score)))
                found.sort(key=lambda item: item['score'], reverse=True)
                kept = []
                for item in found:
                    if all(self._iou(item['box'], accepted['box']) < .45 for accepted in kept):
                        kept.append(item)
                return kept

            merged = infer(frame)
            # If the global detector misses the locked target, inspect a crop
            # around its motion prediction. The crop is enlarged by YOLO's
            # normal letterbox preprocessing, retaining small-drone detail.
            if search_box is not None:
                cx = (search_box[0] + search_box[2]) / 2
                cy = (search_box[1] + search_box[3]) / 2
                bw = max(1., search_box[2] - search_box[0])
                bh = max(1., search_box[3] - search_box[1])
                scale = max(bw, bh)
                neighborhood = max(80., 3. * scale)
                nearby_strong = any(
                    item['score'] >= max(.30, self.confidence)
                    and (((item['box'][0]+item['box'][2])/2 - cx) ** 2
                         + ((item['box'][1]+item['box'][3])/2 - cy) ** 2) ** .5 <= neighborhood
                    for item in merged)
                if not nearby_strong:
                    side = int(max(320., min(960., 6. * scale)))
                    x1 = max(0, min(w-side, int(round(cx-side/2))))
                    y1 = max(0, min(h-side, int(round(cy-side/2))))
                    x2, y2 = min(w, x1+side), min(h, y1+side)
                    local = infer(frame[y1:y2, x1:x2], confidence=min(.08, self.confidence))
                    for item in local:
                        item['box'] = [item['box'][0]+x1, item['box'][1]+y1,
                                       item['box'][2]+x1, item['box'][3]+y1]
                        item['local_search'] = True
                    merged.extend(local)
                    merged.sort(key=lambda item: item['score'], reverse=True)
                    deduped = []
                    for item in merged:
                        if all(self._iou(item['box'], accepted['box']) < .45
                               for accepted in deduped):
                            deduped.append(item)
                    merged = deduped
            # DUT training is mostly daylight. For very dark frames, enhance
            # luminance and retry only when the normal detector is uncertain.
            luminance = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
            best_raw = max((item['score'] for item in merged), default=0.)
            if luminance < 45 and best_raw < .60:
                ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
                ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(ycc[:, :, 0])
                gamma = self._gamma_lut()
                ycc[:, :, 0] = cv2.LUT(ycc[:, :, 0], gamma)
                enhanced = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
                retry = infer(enhanced)
                # Very weak enhanced detections in night noise tend to be
                # lights/buildings, so only accept a meaningful retry result.
                retry = [item for item in retry if item['score'] >= .50]
                if retry:
                    if not merged or max(x['score'] for x in retry) > best_raw + .08:
                        merged = retry
            merged = self._assign_ids(merged)
            self.last_ms = (time.perf_counter() - tick) * 1000
            return merged

    @staticmethod
    def _gamma_lut():
        return np.asarray([min(255, round(((value / 255.) ** .58) * 255))
                           for value in range(256)], dtype=np.uint8)


class SingleDroneLock:
    """Lock the first confident drone and never switch to another detection."""
    def __init__(self, max_misses=12, prediction_display_misses=3):
        self.max_misses = max_misses
        self.prediction_display_misses = max(0, min(int(max_misses),
                                                     int(prediction_display_misses)))
        self.locked = False
        self.pending_box = None
        self.pending_track_id = None
        self.pending_count = 0
        self.source_track_id = None
        self.box = None
        self.velocity = (0., 0.)
        self.stamp = None
        self.score = 0.
        self.misses = 0
        self.appearance = None
        self.identity_appearance = None
        self.position_norm = None
        self.reacquire_mode = False
        self.last_seen_stamp = None
        self.candidate_pending_box = None
        self.candidate_pending_score = 0.
        self.candidate_pending_track_id = None
        self.candidate_pending_stamp = None

    @staticmethod
    def _center(box):
        return ((box[0]+box[2])/2, (box[1]+box[3])/2)

    @staticmethod
    def _shift(box, dx, dy):
        return [box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy]

    def search_box(self, stamp=None, frame=None):
        """Return the motion-predicted target box for local detector search."""
        if self.box is None or not (self.locked or self.reacquire_mode):
            return None
        dt = (.1 if stamp is None or self.stamp is None else
              max(.01, min(1., stamp-self.stamp)))
        box = self._shift(self.box, self.velocity[0]*dt, self.velocity[1]*dt)
        if frame is not None and self.position_norm is not None:
            h, w = frame.shape[:2]
            cx = self.position_norm[0]*w + self.velocity[0]*dt
            cy = self.position_norm[1]*h + self.velocity[1]*dt
            old_cx, old_cy = self._center(box)
            box = self._shift(box, cx-old_cx, cy-old_cy)
        return box

    def sync_from_sam(self, box, stamp=None, frame=None, confirm_detection=False):
        """Advance the identity/motion anchor from an accepted SAM mask.

        SAM can bridge detector gaps, but it must not rewrite the appearance
        template. Only a SAM mask already accepted by the caller's spatial,
        size and appearance checks may update this motion anchor.
        """
        if box is None:
            return None
        measured = list(map(float, box))
        if self.box is not None and stamp is not None and self.stamp is not None:
            dt = max(.01, min(1., stamp-self.stamp))
            old_center = self._center(self.box)
            new_center = self._center(measured)
            dx, dy = new_center[0]-old_center[0], new_center[1]-old_center[1]
            distance = (dx*dx+dy*dy)**.5
            max_step = max(12., min(120., 1200.*dt))
            if distance > max_step:
                ratio = max_step / distance
                measured = self._shift(measured, dx*(ratio-1.), dy*(ratio-1.))
                new_center = self._center(measured)
            measured_speed = ((new_center[0]-old_center[0])/dt,
                              (new_center[1]-old_center[1])/dt)
            speed = (measured_speed[0]**2+measured_speed[1]**2)**.5
            speed_cap = max(240., 4.*max(self.box[2]-self.box[0],
                                         self.box[3]-self.box[1], 1.))
            if speed > speed_cap:
                measured_speed = (measured_speed[0]*speed_cap/speed,
                                  measured_speed[1]*speed_cap/speed)
            self.velocity = (.65*self.velocity[0]+.35*measured_speed[0],
                             .65*self.velocity[1]+.35*measured_speed[1])
        self.box = measured
        if frame is not None:
            h, w = frame.shape[:2]
            cx, cy = self._center(measured)
            self.position_norm = (cx/w, cy/h)
        if stamp is not None:
            self.stamp = stamp
            self.last_seen_stamp = stamp
        if confirm_detection:
            self.locked = True
            self.misses = 0
            if self.candidate_pending_track_id is not None:
                self.source_track_id = self.candidate_pending_track_id
            self.pending_box = list(measured)
            self.pending_track_id = self.source_track_id
            self.pending_count = 2
            self.candidate_pending_box = None
            self.candidate_pending_score = 0.
            self.candidate_pending_track_id = None
            self.candidate_pending_stamp = None
        return measured

    @staticmethod
    def _appearance(frame, box):
        if frame is None:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2-x1 < 4 or y2-y1 < 4:
            return None
        # Detection boxes and user ROIs often include background around a
        # small drone. Use the center crop and combine luminance with color:
        # HSV alone changes sharply when the drone moves from sky to foliage
        # or shadow, while grayscale alone is too weak for drone identity.
        inset_x = int((x2 - x1) * .18)
        inset_y = int((y2 - y1) * .18)
        crop = frame[y1 + inset_y:y2 - inset_y, x1 + inset_x:x2 - inset_x]
        if crop.size == 0:
            crop = frame[y1:y2, x1:x2]
        crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        color_hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(gray_hist, gray_hist, alpha=.65, norm_type=cv2.NORM_L1)
        cv2.normalize(color_hist, color_hist, alpha=.35, norm_type=cv2.NORM_L1)
        return np.concatenate((gray_hist.reshape(-1), color_hist.reshape(-1))).astype(np.float32)

    @staticmethod
    def _appearance_similarity(a, b):
        if a is None or b is None:
            return None
        return 1. - float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))

    def _global_reacquisition(self, candidates, frame, max_distance=700.):
        """Find the anchored target anywhere after a long detector gap.

        Appearance is used as the main identity cue. A single unusually
        confident candidate is a fallback only when no appearance template
        could be formed (for example, a sub-4-pixel initial box).
        """
        if not candidates or self.box is None:
            return None
        reference = max(self.box[2] - self.box[0], self.box[3] - self.box[1], 1.)
        ranked = []
        for item in candidates:
            box = item['box']
            candidate_scale = max(box[2] - box[0], box[3] - box[1], 1.)
            ratio = candidate_scale / reference
            if ratio < .08 or ratio > 6.:
                continue
            score = float(item.get('score', 0.))
            cx, cy = self._center(box)
            anchor_distance = ((cx - self._center(self.box)[0]) ** 2
                               + (cy - self._center(self.box)[1]) ** 2) ** .5
            candidate_appearance = self._appearance(frame, box)
            adaptive_similarity = self._appearance_similarity(self.appearance,
                                                               candidate_appearance)
            identity_similarity = self._appearance_similarity(self.identity_appearance,
                                                               candidate_appearance)
            appearance = max((value for value in (adaptive_similarity, identity_similarity)
                              if value is not None), default=None)
            # Global reacquisition is identity-sensitive. If there is no
            # appearance template (for example, an initial box under 4 px),
            # guessing from detector confidence could lock a different drone.
            # Illumination and background changes can lower color similarity
            # even for the same drone. Keep this gate permissive; the caller
            # still requires a spatially consistent candidate over consecutive frames.
            anchored_strong_detection = score >= .40 and anchor_distance <= 650.
            if (anchor_distance > max_distance
                    or appearance is None or score < .18
                    or (anchor_distance > 700. and appearance < .55)
                    or (appearance < .35 and not anchored_strong_detection)):
                continue
            # Prefer the old target's reachable neighborhood over a static
            # background candidate with a superficially similar histogram.
            quality = (.58 * appearance + .22 * score
                       + .20 * (1. - min(1., anchor_distance / 700.)))
            ranked.append((quality, appearance, item))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        if len(ranked) > 1:
            first, second = ranked[0], ranked[1]
            appearance_close = (first[1] is None or second[1] is None
                                or abs(first[1] - second[1]) < .12)
            if first[0] - second[0] < .10 and appearance_close:
                return None
        return ranked[0][1], ranked[0][2]

    def select(self, box, frame=None):
        """Anchor YOLO association to the user's selected SAM target."""
        self.locked = True
        self.pending_box = list(box)
        self.pending_track_id = None
        self.pending_count = 2
        self.source_track_id = None
        self.box = list(box)
        self.velocity = (0., 0.)
        self.stamp = None
        self.score = 1.
        self.misses = 0
        self.appearance = self._appearance(frame, box)
        self.identity_appearance = (self.appearance.copy()
                                    if self.appearance is not None else None)
        self.reacquire_mode = False
        self.last_seen_stamp = None
        self.candidate_pending_box = None
        self.candidate_pending_score = 0.
        self.candidate_pending_track_id = None
        self.candidate_pending_stamp = None
        if frame is not None:
            h, w = frame.shape[:2]
            self.position_norm = ((box[0]+box[2])/(2*w), (box[1]+box[3])/(2*h))

    def update(self, detections, stamp=None, frame=None):
        if frame is not None:
            h, w = frame.shape[:2]
            if self.position_norm is None and self.box is not None:
                self.position_norm = ((self.box[0]+self.box[2])/(2*w),
                                      (self.box[1]+self.box[3])/(2*h))
        candidates = sorted(detections, key=lambda item: item['score'], reverse=True)
        if (self.candidate_pending_stamp is not None and stamp is not None
                and stamp-self.candidate_pending_stamp > .20):
            self.candidate_pending_box = None
            self.candidate_pending_score = 0.
            self.candidate_pending_track_id = None
            self.candidate_pending_stamp = None
        if not self.locked:
            if self.reacquire_mode:
                elapsed = (max(.01, stamp-self.last_seen_stamp)
                           if stamp is not None and self.last_seen_stamp is not None else .1)
                reference = max(self.box[2]-self.box[0], self.box[3]-self.box[1], 1.)
                reachable = max(24., min(700., 1200.*elapsed + .5*reference))
                match = self._global_reacquisition(candidates, frame, reachable)
                if match is None:
                    self.pending_box = None
                    self.pending_track_id = None
                    self.pending_count = 0
                    return []
                appearance, chosen = match
                # Require the same appearance-consistent candidate to persist
                # across consecutive detector updates before restoring the box.
                # This avoids switching to another drone during crossings.
                candidate_box = list(chosen['box'])
                candidate_id = chosen.get('track_id')
                if self.pending_box is None:
                    self.pending_box = candidate_box
                    self.pending_track_id = candidate_id
                    self.pending_count = 1
                    return []
                pcx, pcy = self._center(self.pending_box)
                ccx, ccy = self._center(candidate_box)
                scale = max(candidate_box[2]-candidate_box[0],
                            candidate_box[3]-candidate_box[1], 1.)
                same_candidate = ((candidate_id is not None
                                   and candidate_id == self.pending_track_id)
                                  or ((ccx-pcx)**2+(ccy-pcy)**2)**.5 <= max(24., 1.5*scale))
                if not same_candidate:
                    self.pending_box = candidate_box
                    self.pending_track_id = candidate_id
                    self.pending_count = 1
                    return []
                self.pending_count += 1
                self.pending_box = candidate_box
                if self.pending_count < 2:
                    return []
                # A verified reappearance still approaches the target at a
                # finite image-space speed; it cannot teleport across frame.
                previous_center = self._center(self.box)
                candidate_center = self._center(candidate_box)
                dt = (.1 if stamp is None or self.stamp is None else
                      max(.01, min(1., stamp-self.stamp)))
                distance = ((candidate_center[0]-previous_center[0])**2
                            + (candidate_center[1]-previous_center[1])**2)**.5
                step = max(12., min(120., 1200.*dt))
                ratio = min(1., step/max(distance, 1e-6))
                center = (previous_center[0] + (candidate_center[0]-previous_center[0])*ratio,
                          previous_center[1] + (candidate_center[1]-previous_center[1])*ratio)
                self.box = self._shift(candidate_box, center[0]-candidate_center[0],
                                       center[1]-candidate_center[1])
                self.score = float(chosen['score'])
                self.source_track_id = chosen.get('track_id')
                self.velocity = (0., 0.)
                self.misses = 0
                self.locked = True
                self.reacquire_mode = False
                self.pending_box = None
                self.pending_track_id = None
                self.pending_count = 0
                self.pending_box = list(self.box)
                self.pending_track_id = self.source_track_id
                self.pending_count = 2
                if frame is not None:
                    self.position_norm = ((self.box[0] + self.box[2]) / (2 * w),
                                          (self.box[1] + self.box[3]) / (2 * h))
                if stamp is not None:
                    self.stamp = stamp
                    self.last_seen_stamp = stamp
                current_appearance = self._appearance(frame, self.box)
                if current_appearance is not None:
                    self.appearance = current_appearance
                return [dict(chosen, box=list(self.box), track_id=1, locked=True,
                             reacquired=True, smoothed=ratio < 1.)]
            if not candidates:
                if self.pending_count == 0:
                    return []
                # A reacquisition candidate must be visible in consecutive
                # detector results. Do not keep drawing a stale pending box.
                self.pending_box = None
                self.pending_track_id = None
                self.pending_count = 0
                return []
            chosen = None
            if self.pending_box is not None:
                same_id = [item for item in candidates if self.pending_track_id is not None
                           and item.get('track_id') == self.pending_track_id]
                if same_id:
                    chosen = same_id[0]
                else:
                    pcx, pcy = self._center(self.pending_box)
                    for item in candidates:
                        cx, cy = self._center(item['box'])
                        scale = max(self.pending_box[2]-self.pending_box[0],
                                    self.pending_box[3]-self.pending_box[1],
                                    item['box'][2]-item['box'][0],
                                    item['box'][3]-item['box'][1], 1.)
                        distance = ((cx-pcx)**2+(cy-pcy)**2)**.5
                        if (DroneDetector._iou(self.pending_box, item['box']) >= .03
                                or distance <= max(64., 2.5*scale)):
                            chosen = item
                            break
            if chosen is None:
                chosen = candidates[0]
                self.pending_count = 1
            else:
                self.pending_count += 1
            self.pending_box = list(chosen['box'])
            self.pending_track_id = chosen.get('track_id')
            self.source_track_id = self.pending_track_id
            self.box = list(chosen['box'])
            self.score = chosen['score']
            appearance = self._appearance(frame, self.box)
            if appearance is not None:
                self.appearance = appearance
                if self.identity_appearance is None:
                    self.identity_appearance = appearance.copy()
            self.stamp = stamp
            self.last_seen_stamp = stamp
            self.locked = self.pending_count >= 2
            return [dict(chosen, track_id=1, locked=self.locked,
                         verifying=not self.locked)]

        dt = .1 if stamp is None or self.stamp is None else max(.01, min(1., stamp-self.stamp))
        predicted = self._shift(self.box, self.velocity[0]*dt, self.velocity[1]*dt)
        pcx, pcy = self._center(predicted)
        if frame is not None and self.position_norm is not None:
            # Keep the target anchor independent of processing resolution.
            pcx = self.position_norm[0]*w + self.velocity[0]*dt
            pcy = self.position_norm[1]*h + self.velocity[1]*dt
        scale = max(self.box[2]-self.box[0], self.box[3]-self.box[1], 1.)
        speed = min(160., (self.velocity[0]**2 + self.velocity[1]**2)**.5)
        gate = max(40., 1.25 * scale, speed * dt * 1.5)
        since_seen = (max(dt, stamp-self.last_seen_stamp)
                      if stamp is not None and self.last_seen_stamp is not None else
                      dt * (self.misses + 1))
        # A detection cannot teleport the lock. Its center must be reachable
        # at a plausible image-space speed since the last observed frame.
        reachable = max(24., min(700., 1200. * since_seen + .5 * scale))
        ranked = []
        for item in candidates:
            box = item['box']
            if item.get('local_search') and float(item.get('score', 0.)) < .07:
                continue
            candidate_scale = max(box[2]-box[0], box[3]-box[1], 1.)
            # Drone box size cannot jump several-fold between detector calls.
            # This rejects large foliage/building false positives before their
            # color histogram can hijack the persistent lock.
            short_gap = self.misses >= 2
            min_ratio, max_ratio = ((.08, 6.) if short_gap else (.12, 2.5))
            if candidate_scale > max_ratio*scale or candidate_scale < min_ratio*scale:
                continue
            cx, cy = self._center(box)
            distance = ((cx-pcx)**2+(cy-pcy)**2)**.5
            overlap = DroneDetector._iou(predicted, box)
            candidate_appearance = self._appearance(frame, box)
            appearance = self._appearance_similarity(self.appearance,
                                                       candidate_appearance)
            identity_similarity = self._appearance_similarity(self.identity_appearance,
                                                               candidate_appearance)
            best_appearance = max((value for value in (appearance, identity_similarity)
                                   if value is not None), default=None)
            # Track IDs are supporting evidence only. They can be reassigned
            # when two similar drones cross, so never accept an ID jump alone.
            id_match = (self.source_track_id is not None
                        and item.get('track_id') == self.source_track_id)
            # A spatially nearby object is not enough to prove it is the
            # selected drone. Reject clear appearance mismatches rather than
            # allowing a neighboring drone or background false positive to
            # take over the lock.
            spatial = (distance <= reachable
                       and (overlap >= .02 or distance <= gate))
            strong_spatial = (overlap >= .08
                              or distance <= max(.55 * gate, .8 * scale))
            # Appearance is only a hard veto when both identity and spatial
            # continuity disagree. A dark drone or a changing background must
            # not be discarded just because its color histogram shifted.
            if (self.identity_appearance is not None and best_appearance is not None
                    and best_appearance < .22 and not strong_spatial and not id_match):
                continue
            # Long-range reacquisition needs a much stronger visual match than
            # ordinary nearby association, to reduce the chance of jumping to
            # a similar drone elsewhere in the frame.
            # Appearance alone cannot pull the lock across the frame: trees,
            # roofs and pavement can share the same coarse color histogram.
            anchored_strong_detection = (short_gap
                                         and distance <= 650.
                                         and float(item.get('score', 0.)) >= .40)
            global_reid = (short_gap and distance <= reachable
                           and best_appearance is not None
                           and float(item.get('score', 0.)) >= .18
                           and (best_appearance >= .35 or anchored_strong_detection)
                           and (distance <= 700. or best_appearance >= .55))
            if not spatial and not global_reid:
                continue
            if spatial:
                cost = .65 * min(1., distance / max(gate, 1.)) + .35 * (1. - overlap)
                if best_appearance is not None:
                    cost += .10 * (1. - best_appearance)
                if id_match:
                    cost -= .06
            else:
                cost = (.45 * min(1., distance / 700.)
                        + .35 * (1. - best_appearance)
                        + .20 * (1. - float(item.get('score', 0.))))
            ranked.append((cost, best_appearance, item, short_gap))

        chosen = None
        if ranked:
            ranked.sort(key=lambda row: row[0])
            # If two visually similar candidates are equally plausible, keep
            # the original lock and wait for evidence instead of switching.
            ambiguous = (len(ranked) > 1
                         and ranked[1][0] - ranked[0][0] < .10
                         and (ranked[0][1] is None or ranked[1][1] is None
                              or abs(ranked[0][1] - ranked[1][1]) < .12))
            if not ambiguous:
                chosen = ranked[0][2]
                reacquired = ranked[0][3]
            else:
                reacquired = False
        else:
            reacquired = False

        pending_started_this_frame = False
        if chosen is not None and self.misses > 0:
            candidate_box = list(chosen['box'])
            if self.candidate_pending_box is None:
                self.candidate_pending_box = candidate_box
                self.candidate_pending_score = float(chosen.get('score', 0.))
                self.candidate_pending_track_id = chosen.get('track_id')
                self.candidate_pending_stamp = stamp
                pending_started_this_frame = True
                chosen = None
                reacquired = False
            else:
                previous_id = self.candidate_pending_track_id
                previous_center = self._center(self.candidate_pending_box)
                current_center = self._center(candidate_box)
                candidate_scale = max(candidate_box[2]-candidate_box[0],
                                      candidate_box[3]-candidate_box[1], 1.)
                delta = (.033 if stamp is None or self.candidate_pending_stamp is None else
                         max(.01, min(.20, stamp-self.candidate_pending_stamp)))
                distance = ((current_center[0]-previous_center[0])**2
                            +(current_center[1]-previous_center[1])**2)**.5
                consistent = ((previous_id is not None
                               and chosen.get('track_id') == previous_id)
                              or distance <= max(24., 1.5*candidate_scale, 1200.*delta))
                if consistent:
                    # A one-frame false positive after a gap cannot take over
                    # the target lock; require the candidate to persist.
                    self.candidate_pending_box = None
                    self.candidate_pending_score = 0.
                    self.candidate_pending_track_id = None
                    self.candidate_pending_stamp = None
                    reacquired = True
                else:
                    self.candidate_pending_box = candidate_box
                    self.candidate_pending_score = float(chosen.get('score', 0.))
                    self.candidate_pending_track_id = chosen.get('track_id')
                    self.candidate_pending_stamp = stamp
                    pending_started_this_frame = True
                    chosen = None
                    reacquired = False

        if chosen is None:
            if not pending_started_this_frame:
                self.candidate_pending_box = None
                self.candidate_pending_score = 0.
                self.candidate_pending_track_id = None
                self.candidate_pending_stamp = None
            self.misses += 1
            # Dampen motion during detector gaps so prediction does not drift
            # far away from a small target while it is blurred or occluded.
            self.velocity = ((0., 0.) if self.misses > 3 else
                             (self.velocity[0] * .5, self.velocity[1] * .5))
            self.box = predicted
            if frame is not None:
                self.position_norm = ((predicted[0]+predicted[2])/(2*w),
                                      (predicted[1]+predicted[3])/(2*h))
            self.stamp = stamp
            if self.misses > self.max_misses:
                # Release a stale lock. The next detector candidates must pass
                # the normal two-observation acquisition check before output
                # resumes, so the UI cannot present an old box as a live target.
                self.locked = False
                self.pending_box = None
                self.pending_track_id = None
                self.pending_count = 0
                self.source_track_id = None
                self.velocity = (0., 0.)
                self.candidate_pending_box = None
                self.candidate_pending_score = 0.
                self.candidate_pending_track_id = None
                self.candidate_pending_stamp = None
                self.reacquire_mode = True
                return []
            # Display prediction only for a very short gap. Keep identity and
            # motion state internally for max_misses so reacquisition can still
            # succeed, but don't leave a stale box on a different object after
            # the camera moves or the target is fully occluded.
            if self.misses <= self.prediction_display_misses:
                return [dict(box=list(predicted), score=self.score, track_id=1,
                             locked=True, predicted=True, missed_frames=self.misses)]
            return []

        old_center = self._center(predicted)
        measured_box = list(chosen['box'])
        target_center = self._center(measured_box)
        displacement = ((target_center[0]-old_center[0])**2
                        + (target_center[1]-old_center[1])**2)**.5
        max_step = max(12., min(120., 1200. * dt))
        if displacement > max_step:
            ratio = max_step / displacement
            eased_center = (old_center[0] + (target_center[0]-old_center[0])*ratio,
                            old_center[1] + (target_center[1]-old_center[1])*ratio)
            dx, dy = eased_center[0]-target_center[0], eased_center[1]-target_center[1]
            self.box = self._shift(measured_box, dx, dy)
            chosen = dict(chosen, box=list(self.box), smoothed=True)
        else:
            self.box = measured_box
        new_center = self._center(self.box)
        if reacquired:
            self.velocity = (0., 0.)
        elif self.misses < self.max_misses:
            measured = ((new_center[0]-old_center[0])/dt,
                        (new_center[1]-old_center[1])/dt)
            speed=(measured[0]**2+measured[1]**2)**.5
            max_speed=max(240.,4.*max(self.box[2]-self.box[0],self.box[3]-self.box[1],1.))
            if speed>max_speed:
                measured=(measured[0]*max_speed/speed,measured[1]*max_speed/speed)
            self.velocity = (.65*self.velocity[0]+.35*measured[0],
                             .65*self.velocity[1]+.35*measured[1])
        self.box = list(chosen['box'])
        if frame is not None:
            self.position_norm = ((self.box[0]+self.box[2])/(2*w),
                                  (self.box[1]+self.box[3])/(2*h))
        self.score = chosen['score']
        self.source_track_id = chosen.get('track_id', self.source_track_id)
        appearance = self._appearance(frame, self.box)
        similarity = self._appearance_similarity(self.appearance, appearance)
        if appearance is not None:
            if self.appearance is None:
                self.appearance = appearance
                if self.identity_appearance is None and appearance is not None:
                    self.identity_appearance = appearance.copy()
            elif similarity is not None and similarity >= .70:
                # Only adapt from a strong identity match. This prevents a
                # partially occluded crop from teaching the lock the obstacle.
                self.appearance = .97 * self.appearance + .03 * appearance
        self.stamp = stamp
        self.last_seen_stamp = stamp
        self.misses = 0
        self.candidate_pending_box = None
        self.candidate_pending_score = 0.
        self.candidate_pending_track_id = None
        self.candidate_pending_stamp = None
        return [dict(chosen, track_id=1, locked=True, reacquired=reacquired)]


class DroneDetectionWorker:
    """Runs drone tracking on the newest camera frame without a frame backlog."""
    def __init__(self, capture, detector, stride=3, max_misses=None):
        self.capture, self.detector, self.stride = capture, detector, max(1, int(stride))
        if max_misses is None:
            _, selected_max_misses, _ = _validation_runtime_selection()
            max_misses = selected_max_misses or 24
        self.target_lock = SingleDroneLock(max_misses=max_misses)
        self.lock = threading.Lock()
        self.result = None
        self.error = None
        self.selection = None
        self.thread = threading.Thread(target=self.run, name='drone-detection', daemon=True)
        self.thread.start()

    def run(self):
        last_seq = -1
        try:
            while not self.capture.stop.is_set():
                packet = self.capture.get()
                if packet is None or packet[0] <= last_seq:
                    self.capture.stop.wait(.003)
                    continue
                if packet[0] % self.stride:
                    last_seq = packet[0]
                    continue
                with self.lock:
                    selection, self.selection = self.selection, None
                if selection is not None:
                    self.target_lock.select(selection[0], selection[1])
                raw_detections = self.detector.detect(
                    packet[2], search_box=self.target_lock.search_box(packet[1], packet[2]))
                detections = self.target_lock.update(raw_detections, packet[1], packet[2])
                with self.lock:
                    self.result = (packet, detections, raw_detections)
                last_seq = packet[0]
        except Exception as exc:
            self.error = str(exc)

    def get(self):
        with self.lock:
            return self.result

    def select(self, box, frame):
        with self.lock:
            self.selection = (list(box), frame.copy())


def draw_detections(frame, detections, source_shape=None):
    """Draw a pinned corner reticle and stable ID around each detected drone."""
    if not detections:
        return frame
    view = frame.copy()
    h, w = view.shape[:2]
    source_h, source_w = source_shape or (h, w)
    sx, sy = w / source_w, h / source_h
    for item in detections:
        x1, y1, x2, y2 = item['box']
        x1, y1, x2, y2 = round(x1*sx), round(y1*sy), round(x2*sx), round(y2*sy)
        color = (0, 220, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        arm = max(8, min(x2-x1, y2-y1)//5)
        for px, py, dx, dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
            cv2.line(view, (px,py), (px+dx*arm,py), color, 3, cv2.LINE_AA)
            cv2.line(view, (px,py), (px,py+dy*arm), color, 3, cv2.LINE_AA)
        track_id = item.get('track_id')
        status = (' VERIFY' if item.get('verifying') else
                  ' LOST/SEARCH' if item.get('searching') else
                  ' SEARCH' if item.get('predicted') else '')
        label = f'DRONE {"#"+str(track_id) if track_id is not None else ""} {item["score"]:.0%}{status}'
        baseline = max(22, y1-8)
        cv2.putText(view, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, color, 2, cv2.LINE_AA)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.drawMarker(view, (cx,cy), color, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
    return view
