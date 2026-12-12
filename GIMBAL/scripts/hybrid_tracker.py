"""External hybrid controller: source SAM, covariance motion gate, ranked recovery."""
from dataclasses import dataclass
from pathlib import Path
import json,time,uuid
import cv2
import numpy as np
from small_target import SmallTargetTracker,bounds,appearance,region,structural_match
from tracking_control import BoxKalman,SimulatedGimbal

@dataclass
class HybridConfig:
    kalman: bool=False
    motion_flow: bool=True
    camera_compensation: bool=False
    min_mask_stability: float=.7
    reid: bool=True
    global_search: bool=True
    recovery_color: bool=True
    object_discovery: bool=False
    drone_recovery: bool=True
    drone_recovery_confidence: float=.12
    drone_recovery_min_similarity: float=.4
    drone_recovery_image_size: int=960
    drone_recovery_tile_size: int=640
    generic_embedding_min: float=.90
    generic_embedding_small_min: float=.82
    generic_tracking_embedding_min: float=.86
    generic_embedding_margin: float=.03
    identity_shape_min: float=.55
    identity_shape_max: float=1.8
    identity_hue_min: float=.35
    motion_gate: float=25.
    process_acceleration: float=100.
    measurement_noise: float=5.
    relative_measurement_noise: float=.03
    search_interval: float=.25
    search_burst_interval: float=.05
    search_burst_seconds: float=2.
    proposal_threshold: float=.75
    proposal_margin: float=.10
    verification_threshold: float=.72
    confirmation_frames: int=3
    search_width: int=320
    search_views: int=2
    min_template: int=8
    scales: tuple=(.25,.4,.6,.8,1.,1.3,1.7,2.)
    max_rate: float=.6
    max_acceleration: float=2.
    dead_zone: float=.02
    gallery_size: int=6
    gallery_update_similarity: float=.85
    partial_similarity: float=.90
    partial_timeout: float=1.2

    def __post_init__(self):
        if min(self.confirmation_frames,self.search_width,self.search_views,self.min_template,self.gallery_size)<1:
            raise ValueError('Hybrid counts and sizes must be positive')
        if min(self.search_interval,self.search_burst_interval,self.search_burst_seconds)<=0 or self.motion_gate<=0 or min(self.max_rate,self.max_acceleration)<=0:
            raise ValueError('Hybrid intervals/gates/limits must be positive')
        if self.relative_measurement_noise<0 or min(self.measurement_noise,self.process_acceleration)<=0:
            raise ValueError('Invalid Kalman noise')
        if self.partial_timeout<=0:raise ValueError('partial_timeout must be positive')
        if min(self.drone_recovery_image_size,self.drone_recovery_tile_size)<320:
            raise ValueError('Drone recovery image/tile sizes must be at least 320')
        if not 0<self.identity_shape_min<=1<=self.identity_shape_max or not 0<=self.identity_hue_min<=1:
            raise ValueError('Invalid identity support thresholds')
        for name in ('min_mask_stability','proposal_threshold','proposal_margin','verification_threshold','gallery_update_similarity','partial_similarity','generic_embedding_min','generic_embedding_small_min','generic_tracking_embedding_min','generic_embedding_margin','drone_recovery_confidence','drone_recovery_min_similarity'):
            if not 0<=getattr(self,name)<=1:raise ValueError(f'Invalid {name}')


def overlap(a,b):
    a=np.asarray(a);b=np.asarray(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

from target_identity import IdentityMemory

class HybridTracker(SmallTargetTracker):
    def __init__(self,base,small_config=None,hybrid_config=None):
        data=json.loads(Path(hybrid_config).read_text(encoding='utf-8-sig')) if hybrid_config else {}
        self.hybrid=HybridConfig(**data)
        self.discovery=None
        if self.hybrid.object_discovery:
            from object_discovery import ObjectDiscovery
            self.discovery=ObjectDiscovery()
            print('Recovery: SSDlite object proposals + SAM identity verification.',flush=True)
        self.drone_detector=None
        self.drone_weights=None
        self.drone_last_probe=-float('inf')
        self.local_drone_probe_stamp=-float('inf')
        self.local_drone_support_box=None
        self.local_drone_support_stamp=-float('inf')
        self.local_drone_support_fresh=False
        self.identity=None
        super().__init__(base,small_config)
    def toggle_feature(self,name):
        if name not in ('kalman','reid','motion_flow'):raise ValueError(name)
        setattr(self.hybrid,name,not getattr(self.hybrid,name))
        if name=='kalman' and self.last_box is not None:self.motion.reset(self.last_box,self.last_stamp)
        print(f'Hybrid {name}={getattr(self.hybrid,name)}',flush=True)
    def reset(self):
        super().reset()
        c=self.hybrid
        self.motion=BoxKalman(c.process_acceleration,c.measurement_noise,c.relative_measurement_noise)
        self.control=SimulatedGimbal(dead_zone=c.dead_zone,max_rate=c.max_rate,max_accel=c.max_acceleration)
        self.identity=None;self.frame_id=0;self.proposal_hits=0;self.proposal_box=None;self.proposal_stamp=None;self.last_probe=-float('inf')
        self.proposal_state=None;self.proposal_roi=None;self.proposal_candidate=None
        self.proposal_stamp=None
        self.drone_last_probe=-float('inf')
        self.local_drone_probe_stamp=-float('inf')
        self.local_drone_support_box=None
        self.local_drone_support_stamp=-float('inf')
        self.local_drone_support_fresh=False
        self.discovery_class=None
        self.reference_embedding=None
        self.predicted=None;self.motion_distance=None;self.top1=self.top2=None
        self.previous_frame=None;self.previous_mask=None;self.previous_stamp=None;self.flow_evidence=None
        self.partial_mask=None;self.partial_evidence=None;self.probe_inference_ms=0.
        self.probe_rejection_reason=None
        self.search_rotation=0
        self.motion_recovery_box=None;self.motion_recovery_hits=0

    def _get_drone_detector(self):
        if self.drone_detector is None:
            from drone_detection import DroneDetector
            self.drone_detector=DroneDetector(weights=self.drone_weights,
                                              confidence=self.hybrid.drone_recovery_confidence,
                                              image_size=self.hybrid.drone_recovery_image_size,
                                              tile_size=self.hybrid.drone_recovery_tile_size)
        return self.drone_detector

    def refine_manual_selection(self,frame,prompt_box):
        """Use the user's box as a hard search region; never choose outside it."""
        if not self.hybrid.drone_recovery:
            return None
        x1,y1,x2,y2=map(float,prompt_box)
        prompt_area=max(1.,(x2-x1)*(y2-y1))
        center=np.array([(x1+x2)/2,(y1+y2)/2])
        diagonal=max(1.,float(np.hypot(x2-x1,y2-y1)))
        try:
            detections=self._get_drone_detector().detect(frame)
        except (FileNotFoundError,RuntimeError) as exc:
            print(f'Drone prompt refinement skipped: {exc}',flush=True)
            return None
        ranked=[]
        for item in detections:
            box=np.asarray(item['box'],dtype=float)
            bx1,by1,bx2,by2=box
            area=max(1.,(bx2-bx1)*(by2-by1))
            candidate_center=(box[:2]+box[2:])/2
            if not (x1<=candidate_center[0]<=x2 and y1<=candidate_center[1]<=y2):
                continue
            if area>4.*prompt_area or float(item.get('score',0.))<max(.20,self.hybrid.drone_recovery_confidence):
                continue
            ix=max(0.,min(x2,bx2)-max(x1,bx1));iy=max(0.,min(y2,by2)-max(y1,by1))
            coverage=ix*iy/area
            if coverage<.5:
                continue
            distance=float(np.linalg.norm(candidate_center-center))/diagonal
            rank=.75*float(item['score'])+.25*coverage-.12*distance
            ranked.append((rank,box.tolist(),float(item['score'])))
        if not ranked:
            return None
        _,box,confidence=max(ranked,key=lambda row:row[0])
        return dict(box=box,confidence=confidence)

    def drone_proposals(self,frame,elapsed):
        """Search globally, ranking candidates against the predicted trajectory."""
        if not self.hybrid.drone_recovery or self.identity is None or self.last_box is None:
            return []
        detections=self._get_drone_detector().detect(frame)
        x1,y1,x2,y2=map(float,self.last_box)
        old_w=max(1.,x2-x1);old_h=max(1.,y2-y1)
        old_area=old_w*old_h
        reference=np.asarray(self.predicted if self.predicted is not None else self.last_box,dtype=float)
        old_center=np.array([(reference[0]+reference[2])/2,(reference[1]+reference[3])/2])
        extent=max(old_w,old_h)
        # Keep global detector candidates in the pool. A purely local distance
        # gate misses the selected drone when motion prediction drifts or the
        # camera pans; the identity verifier and multi-frame confirmation below
        # decide whether a far candidate is really the original target.
        speed=float(np.linalg.norm(self.motion.x[4:6])) if self.hybrid.kalman and self.motion.x is not None else float(np.linalg.norm(self.velocity))
        local_scale=max(160.,extent*2.5)+min(2.,max(0.,elapsed-1.))*80.+min(speed,1500.)*min(elapsed,.8)
        candidates=[]
        for item in detections:
            box=np.asarray(item['box'],dtype=float)
            w,h=box[2]-box[0],box[3]-box[1]
            area=max(0.,w)*max(0.,h)
            if min(w,h)<4 or not .0025<=area/old_area<=12.:
                continue
            center=(box[:2]+box[2:])/2
            distance=float(np.linalg.norm(center-old_center))
            confidence=float(item.get('score',0.))
            if confidence<self.hybrid.drone_recovery_confidence:
                continue
            proximity=np.exp(-distance/max(local_scale,1.))
            # Retain a confidence floor so strong global detections remain
            # eligible after long occlusion, while nearby proposals rank first.
            score=.70*confidence+.30*proximity
            candidates.append(dict(box=box.tolist(),score=score,detector=True,
                                   drone_detector=True,detector_confidence=confidence,
                                   distance=distance,predicted_distance=distance))
        return sorted(candidates,key=lambda c:c['score'],reverse=True)[:8]
    def verify_identity_support(self,frame,mask,recovering=False):
        if self.identity is None or not hasattr(self.identity,'verify_support'):
            return True,'identity_support_unavailable'
        supported,reason=self.identity.verify_support(frame,mask,self.hybrid.identity_shape_min,
            self.hybrid.identity_shape_max,self.hybrid.identity_hue_min)
        if supported:
            # Smooth dark neutral objects otherwise resemble hands/hair in
            # grayscale. Verify their crop with an immutable learned descriptor.
            if (self.reference_embedding is not None and self.discovery is not None
                and getattr(self.identity,'original_hue',None) is None
                and getattr(self.identity,'original_value',255)<80 and self.discovery_class!=1):
                feature=self.discovery.embeddings(frame,[bounds(mask)])[0]
                minimum=self.hybrid.generic_embedding_min if recovering else self.hybrid.generic_tracking_embedding_min
                if float(feature@self.reference_embedding)<minimum:
                    return False,'identity_embedding_mismatch'
            return supported,reason
        if reason in ('identity_neutral_color_mismatch','identity_color_mismatch') and self.last_box is not None:
            # A distant drone may occupy only a small, stable part of a SAM mask.
            # As it shrinks, edge pixels/background alter the color histogram,
            # while its shape and predicted position still identify the target.
            feature,_=appearance(frame,mask)
            references=[ref for ref in [self.anchor,*self.gallery] if ref is not None]
            similarity=max((structural_match(feature,ref) for ref in references),default=-1.) if feature is not None else -1.
            if feature is not None and hasattr(self.identity,'similarity'):
                similarity=max(similarity,self.identity.similarity(feature))
            box=bounds(mask)
            if box is not None:
                target_size=box[2:]-box[:2]
                reference=np.asarray(self.predicted if self.predicted is not None else self.last_box,dtype=float)
                extent=max(*(reference[2:]-reference[:2]),*target_size)
                distance=float(np.linalg.norm((box[:2]+box[2:]-reference[:2]-reference[2:])/2))
                close=overlap(box,reference)>=.15 or distance<=max(24.,1.5*extent)
                small=max(target_size)<=64.
                flow_supported=small and self._small_target_flow_support(box)
                if (small and self.base.last_mask_stability>=.85
                        and similarity>=max(.55,self.hybrid.drone_recovery_min_similarity)
                        and (close or flow_supported)):
                    return True,'small_target_color_continuity'
                if (reason=='identity_neutral_color_mismatch'
                        and self.base.last_mask_stability>=.85
                        and similarity>=self.hybrid.drone_recovery_min_similarity
                        and (overlap(box,self.last_box)>=.3 or distance<=max(24.,1.25*extent))):
                    return True,'neutral_color_continuity'
        if reason!='identity_shape_mismatch':return supported,reason
        # COCO category 1 is a person. A changing pose needs fresh whole-person
        # evidence; a face-sized mask inside a body is not sufficient.
        if self.discovery is None or self.discovery_class!=1:return supported,reason
        feature,_=appearance(frame,mask)
        if feature is None or self.identity.similarity(feature)<self.hybrid.gallery_update_similarity:
            return False,'person_pose_identity_mismatch'
        box=bounds(mask)
        people=self.discovery.proposals(frame,1)
        if not any(overlap(box,p['box'])>=.6 for p in people):
            return False,'person_pose_not_verified'
        return self.identity.verify_support(frame,mask,.25,4.,self.hybrid.identity_hue_min)

    def _small_target_flow_support(self,box):
        """Check a tiny SAM mask against motion of the last confirmed target mask."""
        if (box is None or self.previous_mask is None or self.flow_evidence is None
                or self.base.last_mask_stability<.80):
            return False
        target_size=np.asarray(box)[2:]-np.asarray(box)[:2]
        if max(target_size)>128. or self.flow_evidence.get('inlier_ratio',0.)<.60:
            return False
        if self.flow_evidence.get('points',0)<6:
            return False
        old=bounds(self.previous_mask)
        if old is None:return False
        corners=np.array([[old[0],old[1]],[old[2],old[1]],
                          [old[2],old[3]],[old[0],old[3]]],dtype=float)
        matrix=self.flow_evidence['matrix']
        shifted=corners@matrix[:,:2].T+matrix[:,2]
        flow_box=np.r_[shifted.min(0),shifted.max(0)]
        extent=max(*(flow_box[2:]-flow_box[:2]),*target_size)
        centers=(np.asarray(box)[:2]+np.asarray(box)[2:])/2
        flow_center=(flow_box[:2]+flow_box[2:])/2
        distance=float(np.linalg.norm(centers-flow_center))
        return overlap(box,flow_box)>=.25 or distance<=max(20.,.75*extent)

    def _local_drone_detector_support(self,frame,box,stamp):
        """Confirm a weak small-object mask with a high-resolution local drone scan."""
        self.local_drone_support_fresh=False
        if box is None or not self.hybrid.drone_recovery:
            return False
        box=np.asarray(box,dtype=float)
        size=box[2:]-box[:2]
        if min(size)<4. or max(size)>256. or self.base.last_mask_stability<.80:
            return False
        age=stamp-self.local_drone_support_stamp
        if self.local_drone_support_box is not None and 0.<=age<=.25:
            old=np.asarray(self.local_drone_support_box,dtype=float)
            extent=max(*(old[2:]-old[:2]),*size)
            distance=float(np.linalg.norm((box[:2]+box[2:]-old[:2]-old[2:])/2))
            if overlap(box,old)>=.05 or distance<=max(24.,1.25*extent):
                self.local_drone_support_fresh=True
                return True
        if stamp-self.local_drone_probe_stamp<.15:
            return False
        self.local_drone_probe_stamp=stamp
        reference=np.asarray(self.predicted if self.predicted is not None else self.last_box,dtype=float)
        if reference.shape!=(4,):reference=box.copy()
        center_gap=float(np.linalg.norm((box[:2]+box[2:]-reference[:2]-reference[2:])/2))
        if center_gap<=256.:
            union=np.r_[np.minimum(box[:2],reference[:2]),np.maximum(box[2:],reference[2:])]
        else:
            union=box
        extent=max(*(union[2:]-union[:2]))
        roi=region(frame.shape,union,min(640.,max(256.,extent*3.)))
        x,y,r,b=roi
        try:
            detections=self._get_drone_detector().detect(frame[y:b,x:r])
        except (FileNotFoundError,RuntimeError,cv2.error):
            return False
        box_center=(box[:2]+box[2:])/2
        ranked=[]
        for item in detections:
            confidence=float(item.get('score',0.))
            if confidence<self.hybrid.drone_recovery_confidence:
                continue
            candidate=np.asarray(item['box'],dtype=float)+np.array([x,y,x,y],dtype=float)
            candidate_size=candidate[2:]-candidate[:2]
            if min(candidate_size)<4. or not .003<=np.prod(candidate_size)/max(1.,np.prod(size))<=8.:
                continue
            center=(candidate[:2]+candidate[2:])/2
            distance=float(np.linalg.norm(center-box_center))
            tolerance=max(20.,1.25*max(*size,*candidate_size))
            if overlap(box,candidate)<.05 and distance>tolerance:
                continue
            ranked.append((confidence-distance/max(tolerance,1.),candidate.tolist()))
        if not ranked:
            return False
        _,verified_box=max(ranked,key=lambda row:row[0])
        self.local_drone_support_box=verified_box
        self.local_drone_support_stamp=stamp
        self.local_drone_support_fresh=True
        return True
    def assess(self,frame,mask,stamp):
        self.local_drone_support_fresh=False
        verdict=super().assess(frame,mask,stamp)
        if getattr(self.base,'last_mask_stability',1.)<self.hybrid.min_mask_stability:
            return False,'unstable_sam_mask',bounds(mask),None
        good,reason,box,similarity=verdict
        # A persistent, strongly matching observation may outlive a stale motion
        # prediction. Verify against accepted image evidence before resetting it.
        strong_continuity=False
        if good and box is not None and similarity is not None and similarity>=.9:
            descriptor,_=appearance(frame,mask)
            recent,_=appearance(self.seed_frame,self.seed_mask)
            strong_continuity=structural_match(descriptor,recent)>=.9 and overlap(box,self.last_box)>=.3
        flow_supported=(not good and reason in ('appearance_gate','motion_gate')
                        and self._small_target_flow_support(box))
        local_supported=(not good and reason in ('appearance_gate','motion_gate')
                         and self._local_drone_detector_support(frame,box,stamp))
        if flow_supported:
            good=True;reason='small_target_flow_continuity';strong_continuity=True
        elif local_supported:
            good=True;reason='local_drone_detector_support';strong_continuity=True
        if not good:
            self.motion_recovery_box=None;self.motion_recovery_hits=0
        if box is not None and self.seed_mask is not None:
            ratio=float(mask.sum()/max(1,self.seed_mask.sum()))
            if .25<=ratio<.85:
                from motion_flow import partial_support
                evidence=partial_support(self.seed_frame,self.seed_mask,frame,mask,self.predicted)
                if evidence and evidence['texture']>=self.cfg.texture_min and evidence['containment']>=.90 and evidence['similarity']>=self.hybrid.partial_similarity:
                    if self.bad or stamp-self.last_stamp>self.hybrid.partial_timeout:
                        return False,'partial_timeout_requires_recovery',box,similarity
                    self.partial_mask=mask.copy();self.partial_evidence=evidence
                    # Parent quarantines this observation; retain only its visible mask.
                    return False,'partial_observation_frozen_memory',box,similarity
        if good and self.identity is not None and hasattr(self.identity,'verify_support'):
            supported,support_reason=self.verify_identity_support(frame,mask)
            if not supported:
                local_identity_support=(support_reason in ('identity_shape_mismatch','identity_color_mismatch',
                                                           'identity_neutral_color_mismatch')
                                        and self._local_drone_detector_support(frame,box,stamp))
                if (flow_supported and support_reason in
                        ('identity_color_mismatch','identity_neutral_color_mismatch')) or local_identity_support:
                    supported=True
                    if local_identity_support:
                        strong_continuity=True
                else:
                    self.motion_recovery_box=None;self.motion_recovery_hits=0
                    return False,support_reason,box,similarity
        if self.bad>=self.cfg.lost_after and not self.hits and self.hybrid.reid:
            return False,'requires_ranked_recovery',box,similarity
        if self.bad and self.hybrid.reid and good:
            # Short uncertainty can recover through the established continuous track;
            # an unrelated mask must use ranked search after LOST.
            if not strong_continuity and (similarity is None or similarity<self.cfg.gallery_update_similarity or overlap(box,self.predicted or self.last_box)<.5):
                return False,'uncertain_continuity_gate',box,similarity
        # Controller gating runs before parent's accepted-memory update.
        if good and self.hybrid.kalman and self.motion.x is not None:
            self.motion_distance=self.motion.innovation(box)
            motion_limit=self.hybrid.motion_gate
            current_size=np.asarray(box)[2:]-np.asarray(box)[:2]
            if (max(current_size)<=96. and self.base.last_mask_stability>=.85
                    and similarity is not None and similarity>=.35):
                motion_limit=max(motion_limit,128.)
            if self.motion_distance>motion_limit:
                flow_ok=(self._small_target_flow_support(box)
                         or self._local_drone_detector_support(frame,box,stamp))
                descriptor,_=appearance(frame,mask)
                recent,_=appearance(self.seed_frame,self.seed_mask)
                recent_similarity=structural_match(descriptor,recent)
                if self.flow_evidence and self.previous_mask is not None and recent_similarity>=.8:
                    old=bounds(self.previous_mask);corners=np.array([[old[0],old[1]],[old[2],old[1]],[old[2],old[3]],[old[0],old[3]]])
                    shifted=corners@self.flow_evidence['matrix'][:,:2].T+self.flow_evidence['matrix'][:,2]
                    flowbox=np.r_[shifted.min(0),shifted.max(0)]
                    flow_ok=overlap(box,flowbox)>=.5
                if not flow_ok:
                    if strong_continuity:
                        self.motion_recovery_hits=self.motion_recovery_hits+1 if self.motion_recovery_box is not None and overlap(box,self.motion_recovery_box)>=.5 else 1
                        self.motion_recovery_box=box.copy()
                        if self.motion_recovery_hits>=2:
                            self.motion.reset(box,stamp)
                            self.motion_distance=0.
                            self.motion_recovery_box=None;self.motion_recovery_hits=0
                            return True,'verified_motion_reset',box,similarity
                    else:
                        self.motion_recovery_box=None;self.motion_recovery_hits=0
                    return False,'kalman_gate',box,similarity
                self.motion.P+=np.diag([25.]*4+[400.]*4)
            else:
                self.motion_recovery_box=None;self.motion_recovery_hits=0
        return good,reason,box,similarity
    def verify_proposal(self,frame,stamp,candidate):
        # Source initializes a new state dictionary; preserve prior state by reference.
        base=self.base;p=base.predictor
        snapshot=(p.condition_state,p.frame_idx,base.active,base.state,base.shape)
        accepted=False;valid_proposal=False
        self.probe_rejection_reason=None
        try:
            candidate_box=candidate['box']
            continuing=self.proposal_state is not None and self.proposal_hits>0
            if continuing and self.proposal_roi is not None:
                roi=self.proposal_roi
            else:
                extent=max(candidate_box[2]-candidate_box[0],candidate_box[3]-candidate_box[1])
                roi=region(frame.shape,np.asarray(candidate_box,float),max(128.,extent*3.))
            x,y,r,b=roi
            crop=frame[y:b,x:r]
            local_box=[candidate_box[0]-x,candidate_box[1]-y,candidate_box[2]-x,candidate_box[3]-y]
            result=base.step(crop,stamp,local_box)
            self.probe_inference_ms=result.get('inference_ms',0.)
            for attempt in range(2 if continuing else 1):
                support_reason=None
                local_mask=result.get('mask')
                mask=None
                if local_mask is not None:
                    mask=np.zeros(frame.shape[:2],dtype=bool)
                    mask[y:b,x:r]=local_mask
                bb=bounds(mask) if mask is not None else None
                feature,texture=appearance(frame,mask) if bb is not None else (None,0.)
                drone_candidate=bool(candidate.get('drone_detector'))
                similarity=self.identity.similarity(feature) if feature is not None else -1.
                if drone_candidate and feature is not None:
                    references=[ref for ref in [self.anchor,*self.gallery] if ref is not None]
                    similarity=max(similarity,max((structural_match(feature,ref) for ref in references),default=-1.))
                tiny_drone=(drone_candidate and
                            max(candidate_box[2]-candidate_box[0],candidate_box[3]-candidate_box[1])<=32.)
                min_similarity=(.25 if tiny_drone else self.hybrid.drone_recovery_min_similarity
                                if drone_candidate else self.hybrid.verification_threshold)
                min_overlap=(.20 if tiny_drone else .35) if drone_candidate else .4
                if drone_candidate:
                    detector_mask=np.zeros(frame.shape[:2],dtype=bool)
                    dx1,dy1,dx2,dy2=[int(round(v)) for v in candidate_box]
                    dx1,dx2=max(0,dx1),min(frame.shape[1],dx2)
                    dy1,dy2=max(0,dy1),min(frame.shape[0],dy2)
                    if dx2>dx1 and dy2>dy1:
                        detector_mask[dy1:dy2,dx1:dx2]=True
                        detector_feature,_=appearance(frame,detector_mask)
                        if detector_feature is not None:
                            similarity=max(similarity,self.identity.similarity(detector_feature))
                verified=(bb is not None and result.get('mask_stability',0)>=max(.80,self.hybrid.min_mask_stability)
                          and texture>=(2. if tiny_drone else 6) and similarity>=min_similarity
                          and overlap(bb,candidate_box)>=min_overlap)
                if verified and hasattr(self.identity,'verify_support'):
                    verified,support_reason=self.verify_identity_support(frame,mask,recovering=True)
                    if (not verified and drone_candidate
                            and support_reason in ('identity_shape_mismatch','identity_color_mismatch',
                                                   'identity_neutral_color_mismatch')
                            and result.get('mask_stability',0)>=.85
                            and similarity>=min_similarity
                            and overlap(bb,candidate_box)>=(.25 if tiny_drone else .55)):
                        verified=True
                if verified:break
                if continuing and attempt==0:
                    # A tight box may omit a small returning target. Fall back
                    # to its provisional temporal memory, with identical gates.
                    p.condition_state,p.frame_idx,base.active,base.state,base.shape=self.proposal_state
                    result=base.step(crop,stamp)
                    self.probe_inference_ms+=result.get('inference_ms',0.)
            if not verified:
                self.probe_rejection_reason=support_reason or 'candidate_quality_gate'
                return None
            result['inference_ms']=self.probe_inference_ms
            result['mask']=mask
            result['box']=[int(bb[0]),int(bb[1]),int(bb[2]-1),int(bb[3]-1)]
            result['dx']=(bb[0]+bb[2]-1-frame.shape[1])/2
            result['dy']=(bb[1]+bb[3]-1-frame.shape[0])/2
            result['crop_box']=list(roi)
            valid_proposal=True
            if self.proposal_box is not None and candidate.get('drone_detector'):
                old_center=(self.proposal_box[:2]+self.proposal_box[2:])/2
                new_center=(bb[:2]+bb[2:])/2
                extent=max(*(self.proposal_box[2:]-self.proposal_box[:2]),*(bb[2:]-bb[:2]))
                dt=max(0.,stamp-(self.proposal_stamp if self.proposal_stamp is not None else stamp))
                velocity=(self.motion.x[4:6] if self.hybrid.kalman and self.motion.x is not None
                          else self.velocity)
                expected=old_center+velocity*dt
                tolerance=max(32.,1.5*extent,float(np.linalg.norm(velocity))*dt*1.8+20.)
                consecutive=float(np.linalg.norm(new_center-expected))<=tolerance
            else:
                consecutive=self.proposal_box is not None and overlap(bb,self.proposal_box)>.3
            self.proposal_hits=self.proposal_hits+1 if consecutive else 1
            self.proposal_box=bb
            self.proposal_stamp=stamp
            self.proposal_candidate=dict(candidate)
            if self.proposal_hits<self.hybrid.confirmation_frames:return None
            if (candidate.get('drone_detector') and self.identity is not None
                    and result.get('mask_stability',0.)>=.85
                    and similarity>=self.hybrid.drone_recovery_min_similarity):
                # The detector plus multi-frame SAM check has verified a new
                # view of the selected drone; retain it for small-target matches.
                self.identity.update(frame,mask,self.hybrid,support_verified=True,
                                     minimum_similarity=.55)
            self.seed_frame=frame.copy();self.seed_mask=mask.copy();self.last_box=bb;self.last_stamp=stamp
            self.roi=roi;self.state='TRACKING';self.bad=self.hits=0
            self.velocity=np.zeros(2);self.reacquired+=1
            self.motion.reset(bb,stamp);accepted=True
            result.update(status='RECOVERED',transition_reason='ranked_sam_verified',appearance_score=similarity,
                          recovery_policy='hybrid',reacquired=self.reacquired)
            return result
        finally:
            if not valid_proposal:
                self.proposal_hits=0;self.proposal_box=None;self.proposal_stamp=None;self.proposal_state=None;self.proposal_roi=None;self.proposal_candidate=None
            elif not accepted:
                self.proposal_state=(p.condition_state,p.frame_idx,base.active,base.state,base.shape)
                self.proposal_roi=roi
            else:
                self.proposal_state=None;self.proposal_roi=None;self.proposal_candidate=None;self.proposal_stamp=None
            if not accepted:
                p.condition_state,p.frame_idx,base.active,base.state,base.shape=snapshot
    def step(self,frame,stamp,box=None):
        tick=time.perf_counter();events=[];recovered=False;before=self.state
        manual_prompt=None;refined_selection=None
        if box is not None:
            manual_prompt=list(map(float,box))
            refined_selection=self.refine_manual_selection(frame,box)
            if refined_selection is not None:
                box=refined_selection['box']
                events.append('DRONE_PROMPT_REFINED')
        if box is None and self.seed_frame is not None and frame.shape!=self.seed_frame.shape:
            self.reset();events.append('RESOLUTION_CHANGED_RESELECT')
        self.flow_evidence=None
        self.partial_mask=None;self.partial_evidence=None
        if self.previous_stamp is not None and stamp-self.previous_stamp>.25:
            self.previous_frame=None;self.previous_mask=None;self.previous_stamp=None
        if box is None and self.motion.x is not None:
            self.predicted=self.motion.predict(stamp) if self.hybrid.kalman else self.last_box.tolist()
            if self.previous_frame is not None and self.previous_frame.shape==frame.shape and self.previous_mask is not None:
                from motion_flow import estimate_motion
                if self.hybrid.camera_compensation and self.hybrid.kalman:
                    camera=estimate_motion(self.previous_frame,frame,self.previous_mask,False)
                    if camera is not None:
                        shift=camera['matrix'][:,2];self.motion.x[:2]+=shift
                        self.predicted=self.motion.box()
                if self.hybrid.motion_flow:
                    self.flow_evidence=estimate_motion(self.previous_frame,frame,self.previous_mask)

        if box is not None:events.append('INITIALIZING')
        if box is None and self.identity is not None and self.bad>=self.cfg.lost_after and not self.hits and self.hybrid.reid:
            # Once LOST, do not run doomed propagation plus a second SAM prompt.
            # The frozen bank is left intact until a ranked proposal needs SAM.
            result=dict(status='REDETECTING',mask=None,box=None,dx=None,dy=None,valid=False,
                        inference_ms=0.,predictor_called=False,captured=stamp,
                        transition_reason='search_interval_wait',target_mode=self.target_mode,
                        source_width=frame.shape[1],source_height=frame.shape[0])
        else:
            result=super().step(frame,stamp,box)
        partial=self.partial_mask is not None
        if partial:
            bb=bounds(self.partial_mask)
            self.bad=self.hits=0;self.state='UNCERTAIN'
            result.update(status='UNCERTAIN',mask=self.partial_mask,box=[int(bb[0]),int(bb[1]),int(bb[2]-1),int(bb[3]-1)],
                          valid=True,dx=None,dy=None,control_gain=0.,partial_observation=True,memory_frozen=True,
                          partial_evidence=self.partial_evidence)
        if box is not None and result.get('valid'):
            self.identity=IdentityMemory(frame,result['mask']);self.motion.reset(bounds(result['mask']),stamp)
            if self.discovery is not None:
                self.discovery_class=self.discovery.selected_class(frame,bounds(result['mask']))
                if self.discovery_class!=1 and hasattr(self.discovery,'embeddings'):
                    self.reference_embedding=self.discovery.embeddings(frame,[bounds(result['mask'])])[0]
        if result.get('valid') and not partial and self.motion.x is not None and box is None:
            if self.hybrid.kalman:self.motion.update(bounds(result['mask']))
            else:self.motion.reset(bounds(result['mask']),stamp)
            if self.identity is not None and self.hybrid.reid:
                self.identity.update(frame,result['mask'],self.hybrid,support_verified=True,
                                     minimum_similarity=.35 if self.local_drone_support_fresh else None)
        if not result.get('valid') and self.identity is not None and self.bad>=self.cfg.lost_after:
            elapsed=stamp-self.last_stamp
            # Four orientation passes share the old full-search interval.
            interval=self.hybrid.search_burst_interval if elapsed<=self.hybrid.search_burst_seconds else self.hybrid.search_interval/4
            if self.hybrid.reid and self.hybrid.global_search and (self.proposal_hits>0 or stamp-self.last_probe>=interval):
                self.last_probe=stamp;events.append('REDETECTING')
                elapsed=stamp-self.last_stamp
                uncertainty=3*float(np.sqrt(np.max(np.diag(self.motion.P)[:2]))) if self.hybrid.kalman else 0.
                radius=max(32.,float(np.linalg.norm(self.last_box[2:]-self.last_box[:2]))*2+uncertainty)
                result['search_stage']='LOCAL' if elapsed<.5 else ('EXPANDED' if elapsed<1. else 'GLOBAL')
                probe_start=time.perf_counter()
                confirming=self.proposal_hits>0 and self.proposal_box is not None
                if confirming:
                    ranked=[dict(self.proposal_candidate or {},box=self.proposal_box.tolist(),
                                 score=self.top1 or 0.,rotation=self.search_rotation)]
                else:
                    drone_ranked=[]
                    drone_interval=.15 if elapsed<=self.hybrid.search_burst_seconds else .35
                    if stamp-self.drone_last_probe>=drone_interval:
                        self.drone_last_probe=stamp
                        drone_ranked=self.drone_proposals(frame,elapsed)
                    if drone_ranked:
                        ranked=drone_ranked
                    else:
                        # Keep the selected target's visual recovery paths as
                        # fallbacks when the drone detector has no match.
                        ranked=(self.discovery.proposals(frame,self.discovery_class)
                                if self.discovery is not None and self.discovery_class is not None else [])
                        if not ranked:
                            generic=[]
                            if self.reference_embedding is not None and hasattr(self.identity,'generator'):
                                generic=self.identity.generator.dark_region_proposals(self.identity,frame)
                            if not generic:
                                generic=self.identity.proposals(frame,self.hybrid,self.predicted,local=elapsed<1.,radius_px=radius,rotation=self.search_rotation)
                            if generic and self.reference_embedding is not None and self.discovery is not None:
                                candidates=generic[:12]
                                features=self.discovery.embeddings(frame,[c['box'] for c in candidates])
                                scored=[]
                                for candidate,feature in zip(candidates,features):
                                    similarity=float(feature@self.reference_embedding)
                                    x1,y1,x2,y2=candidate['box']
                                    minimum=(self.hybrid.generic_embedding_small_min
                                             if min(x2-x1,y2-y1)<64 else self.hybrid.generic_embedding_min)
                                    if similarity>=minimum:
                                        scored.append(dict(candidate,template_score=candidate['score'],score=similarity,embedding=True))
                                generic=sorted(scored,
                                    key=lambda c:c['score'],reverse=True)
                            ranked=generic
                result.update(proposal_search_ms=(time.perf_counter()-probe_start)*1000,search_rotation=self.search_rotation*90)
                if elapsed<1. and self.predicted is not None:
                    c=(np.array(self.predicted[:2])+self.predicted[2:])/2
                    result['search_box']=[max(0,c[0]-radius),max(0,c[1]-radius),min(frame.shape[1],c[0]+radius),min(frame.shape[0],c[1]+radius)]
                # Global matching discovers a location; SAM then confirms its
                # continuity. Requiring a fresh global template peak on every
                # confirmation frame breaks recovery as a returning object moves.
                self.top1=ranked[0]['score'] if ranked else None
                self.top2=ranked[1]['score'] if len(ranked)>1 else None
                margin=self.hybrid.generic_embedding_margin if ranked and ranked[0].get('embedding') else self.hybrid.proposal_margin
                if ranked and not confirming and not ranked[0].get('detector') and not ranked[0].get('embedding') and (self.top2 is None or self.top1-self.top2>=margin):
                    competitor=self.identity.competing_score(frame,self.hybrid,ranked[0])
                    if competitor is not None:self.top2=max(self.top2 if self.top2 is not None else -1.,competitor)
                    result['proposal_search_ms']=(time.perf_counter()-probe_start)*1000
                if ranked and (self.top2 is None or self.top1-self.top2>=margin):
                    result['candidate_box']=ranked[0]['box']
                    found=self.verify_proposal(frame,stamp,ranked[0])
                    if found is not None:result=found;recovered=True
                    else:
                        result.update(inference_ms=result.get('inference_ms',0.)+self.probe_inference_ms,predictor_called=True,
                                      transition_reason='candidate_probation' if self.proposal_hits else (self.probe_rejection_reason or 'candidate_rejected'))
                else:
                    self.proposal_hits=0;self.proposal_box=None;self.proposal_stamp=None;self.proposal_state=None;self.proposal_roi=None;self.proposal_candidate=None
                    result['transition_reason']='ambiguous_candidates' if ranked else 'no_structural_candidate'
                if not recovered:result['status']='REDETECTING'
                if not self.proposal_hits:self.search_rotation=(self.search_rotation+1)%4
        if self.identity is None and box is None:result['status']='IDLE'
        if 'RESOLUTION_CHANGED_RESELECT' in events:result['transition_reason']='resolution_changed_reselect'
        confirmed=bool(result.get('valid')) and not partial;h,w=frame.shape[:2]
        aim_center=[result['dx']+w/2,result['dy']+h/2] if confirmed else None
        # Lead the simulated gimbal slightly into the measured flight direction.
        # Keep the horizon short so noisy velocity estimates cannot pull the aim
        # far away from a currently confirmed target.
        if confirmed and self.hybrid.kalman and self.motion.x is not None:
            lead_box=self.motion.forecast(.12)
            if lead_box is not None:
                aim_center=[(lead_box[0]+lead_box[2])/2,(lead_box[1]+lead_box[3])/2]
        error=[(aim_center[0]-w/2)/(w/2),(aim_center[1]-h/2)/(h/2)] if aim_center else None
        if confirmed:
            self.previous_frame=frame.copy()
            self.previous_mask=result['mask'].copy()
            self.previous_stamp=stamp
        self.frame_id+=1
        import torch
        result.update(target_id=self.identity.target_id if self.identity else None,frame_id=self.frame_id,
                      transition=f'{before}->{result["status"]}',engine='enhanced',
                      timestamp=stamp,state=result['status'],bbox=result.get('box'),
                      target_center=[result['dx']+w/2,result['dy']+h/2] if confirmed else None,
                      aim_center=aim_center,aim_lead_s=.12 if confirmed and self.hybrid.kalman else 0.,
                      normalized_error_x=error[0] if error else None,normalized_error_y=error[1] if error else None,
                      target_velocity=self.motion.x[4:6].tolist() if self.hybrid.kalman and self.motion.x is not None else None,
                      identity_score=result.get('appearance_score'),tracking_quality=result.get('mask_stability'),
                      flow_inlier_ratio=self.flow_evidence['inlier_ratio'] if self.flow_evidence else None,
                      is_visible=bool(result.get('valid')),is_confirmed=confirmed,recommended_control_mode='TRACK' if confirmed else 'HOLD',
                      gimbal_command=self.control.step(error,stamp,confirmed),kalman_box=self.predicted if self.hybrid.kalman else None,
                      kalman_innovation=self.motion_distance,proposal_top1=self.top1,proposal_top2=self.top2,
                      identity_gallery=1+len(self.identity.views) if self.identity else 0,
                      features=dict(kalman=self.hybrid.kalman,reid=self.hybrid.reid,flow=self.hybrid.motion_flow),
                      gpu_allocated_mb=torch.cuda.memory_allocated()/1048576 if torch.cuda.is_available() else None,
                      state_events=events+(['RECOVERED'] if recovered else []),pipeline_ms=(time.perf_counter()-tick)*1000)
        if manual_prompt is not None:
            result['manual_prompt_box']=manual_prompt
            result['drone_prompt_refined']=refined_selection is not None
            if refined_selection is not None:
                result['drone_prompt_confidence']=refined_selection['confidence']
        if self.hybrid.kalman and self.motion.x is not None:
            future=self.motion.forecast(.30)
            result['prediction_horizon_s']=.30
            result['flight_path']=[self.motion.x[:2].tolist(),
                                   (self.motion.x[:2]+self.motion.x[4:6]*.30).tolist()]
            result['predicted_center']=(self.motion.x[:2]+self.motion.x[4:6]*.30).tolist()
            if not confirmed:
                result['predicted_box']=future
        return result
