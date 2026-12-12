"""Camera-facing adapter for the project's SAMURAI streaming tracker."""
from live_tracker import LiveTracker


class SamuraiCameraTracker:
    """Track the manually selected object with SAMURAI's temporal memory."""

    target_mode = 'SAM_ONLY'

    def __init__(self, checkpoint, image_size=512, memory=24, min_iou=.5,
                 max_gap=1., cuda_graph=True, amp_dtype='bf16'):
        self.tracker = LiveTracker(
            checkpoint=checkpoint,
            memory=memory,
            min_iou=min_iou,
            max_gap=max_gap,
            image_size=image_size,
            cuda_graph=cuda_graph,
            amp_dtype=amp_dtype,
        )
        # The selected target is a drone. Use SAMURAI's mask confidence, with no
        # person-specific displacement/area gates on small or fast motion.
        self.tracker.policy = 'drone'
        self.state = 'WAIT_SELECTION'
        self.target_center_norm = None
        self.target_box_norm = None
        self.last_reacquire_seq = None

    def warmup(self):
        self.tracker.warmup()
        self.state = 'WAIT_SELECTION'

    def reset(self):
        self.tracker.reset()
        self.state = 'WAIT_SELECTION'
        self.target_center_norm = None
        self.target_box_norm = None
        self.last_reacquire_seq = None

    def step(self, frame, stamp, box=None, mask_prompt=None, support_boxes=None, detector_seq=None):
        before = self.state
        detector_reacquired = False
        h, w = frame.shape[:2]
        if box is not None:
            self.last_reacquire_seq = None
            self.target_center_norm = ((box[0]+box[2])/(2*w), (box[1]+box[3])/(2*h))
            self.target_box_norm = (box[0]/w, box[1]/h, box[2]/w, box[3]/h)
        anchored = []
        if self.target_center_norm is not None:
            ax, ay = self.target_center_norm[0]*w, self.target_center_norm[1]*h
            if self.target_box_norm is None:
                anchor_area, anchor_diag = 0., 1.
            else:
                aw=(self.target_box_norm[2]-self.target_box_norm[0])*w
                ah=(self.target_box_norm[3]-self.target_box_norm[1])*h
                anchor_area=max(aw*ah,1.)
                anchor_diag=max((aw*aw+ah*ah)**.5,1.)
            for item in (support_boxes or []):
                candidate=item['box']
                cw,ch=candidate[2]-candidate[0],candidate[3]-candidate[1]
                if item.get('searching') or min(cw,ch)<4 or max(cw,ch)>180:
                    continue
                cx,cy=(candidate[0]+candidate[2])/2,(candidate[1]+candidate[3])/2
                distance=((cx-ax)**2+(cy-ay)**2)**.5
                area_ratio=(cw*ch)/anchor_area
                if distance<=max(180.,2.5*anchor_diag) and (anchor_area==0 or .025<=area_ratio<=12.):
                    anchored.append(item)
            # Advance the normalized identity anchor only on a strong, nearby
            # YOLO observation with drone-like dimensions. SAM masks alone
            # cannot move the anchor onto a tree or roof.
            reliable=[]
            for item in anchored:
                candidate=item['box']; cw=candidate[2]-candidate[0]; ch=candidate[3]-candidate[1]
                ratio=(cw*ch)/anchor_area if anchor_area else 1.
                if (not item.get('predicted') and item.get('score',0.)>=.82
                        and .12<=ratio<=8.):
                    cx,cy=(candidate[0]+candidate[2])/2,(candidate[1]+candidate[3])/2
                    dist=((cx-ax)**2+(cy-ay)**2)**.5
                    if dist <= max(100., anchor_diag):
                        reliable.append((dist-item['score']*24.,item))
            if reliable:
                item=min(reliable,key=lambda row:row[0])[1]
                candidate=item['box']
                self.target_center_norm=((candidate[0]+candidate[2])/(2*w),
                                         (candidate[1]+candidate[3])/(2*h))
                self.target_box_norm=(candidate[0]/w,candidate[1]/h,candidate[2]/w,candidate[3]/h)
            if (box is None and self.tracker.lost and anchored and detector_seq is not None
                    and detector_seq != self.last_reacquire_seq):
                # Recover only from detections close to the last detector-backed
                # normalized position, never from the highest score anywhere.
                ax,ay=self.target_center_norm[0]*w,self.target_center_norm[1]*h
                item=min(anchored,key=lambda q:(((q['box'][0]+q['box'][2])/2-ax)**2+
                                                ((q['box'][1]+q['box'][3])/2-ay)**2)**.5-
                                               q.get('score',0.)*24.)
                box=list(item['box'])
                detector_reacquired=True
                self.last_reacquire_seq=detector_seq
        else:
            anchored=list(support_boxes or [])
        result = self.tracker.step(
            frame,
            stamp,
            box=box,
            continue_lost=True,
            mask_prompt=mask_prompt,
            support_boxes=anchored,
        )
        sam_valid = result.get('box') is not None and result.get('mask') is not None
        fallback = None
        if not sam_valid and self.target_center_norm is not None:
            ax, ay = self.target_center_norm[0]*w, self.target_center_norm[1]*h
            options = []
            for item in anchored:
                if item.get('searching') or not item.get('locked'):
                    continue
                score = float(item.get('score', 0.))
                if (item.get('predicted') and score < .35) or (not item.get('predicted') and score < .12):
                    continue
                candidate = item['box']
                cx, cy = (candidate[0]+candidate[2])/2, (candidate[1]+candidate[3])/2
                distance = ((cx-ax)**2+(cy-ay)**2)**.5
                options.append((distance-score*24., item))
            if options:
                fallback = min(options, key=lambda row: row[0])[1]
                result['box'] = list(fallback['box'])
                result['mask'] = None
                result['dx'] = (result['box'][0]+result['box'][2])/2-w/2
                result['dy'] = (result['box'][1]+result['box'][3])/2-h/2
        valid = sam_valid or fallback is not None
        fallback_observed = fallback is not None and not fallback.get('predicted')
        self.state = 'TRACKING' if valid else ('WAIT_SELECTION' if box is None and before == 'WAIT_SELECTION'
                                               else 'SEARCHING')
        result.update(
            status=self.state,
            state=self.state,
            valid=bool(valid),
            is_confirmed=bool(sam_valid or fallback_observed),
            target_mode=self.target_mode,
            engine='samurai',
            transition=f'{before}->{self.state}',
            transition_reason=result.get('sam_reason', 'samurai_mask'),
            pipeline_ms=result.get('inference_ms', 0.),
            captured=stamp,
            predictor_called=result.get('predictor_called', True),
            control_gain=(1. if sam_valid else (.65 if fallback_observed else .25)) if valid else 0.,
            detector_reacquired=detector_reacquired,
            detector_fallback=fallback is not None,
            detector_observed=fallback_observed,
            detector_anchor_candidates=len(anchored),
            target_anchor_norm=self.target_center_norm,
        )
        if valid:
            x1, y1, x2, y2 = result['box']
            result['target_pixels'] = [x2-x1+1, y2-y1+1]
            result['target_center'] = [(x1+x2)/2, (y1+y2)/2]
            result['target_center_norm'] = [((x1+x2)/(2*w)), ((y1+y2)/(2*h))]
            result['target_box_norm'] = [x1/w, y1/h, x2/w, y2/h]
        if not valid:
            result.update(box=None, mask=None, dx=None, dy=None, control_gain=0.)
        return result

    def label(self, correct, stamp=None, attempt_id=None):
        # Keep this adapter compatible with the camera's optional feedback key.
        return False

    def close(self):
        self.reset()

