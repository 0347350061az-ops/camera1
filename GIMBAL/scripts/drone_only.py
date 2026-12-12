"""Lightweight webcam/video mode: detect and pin one drone, without SAM."""
import argparse
import time
from pathlib import Path

import cv2

from drone_detection import DroneDetector, SingleDroneLock, draw_detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0', help='camera index or video path')
    parser.add_argument('--drone-weights', type=Path, default=None,
                        help='defaults to the DUT fine-tuned drone model')
    parser.add_argument('--confidence', type=float, default=.30)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--tile-size', type=int, default=480,
                        help='smaller tiles enlarge distant drones before inference')
    args = parser.parse_args()

    source = int(args.source) if args.source.isdecimal() else args.source
    capture = cv2.VideoCapture(source, cv2.CAP_ANY)
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open camera/video: {args.source}')
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    detector = DroneDetector(args.drone_weights, args.confidence, args.size, args.tile_size)
    target = SingleDroneLock(max_misses=20)
    window = 'SOURCE DRONE TRACKING'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 640, 480)
    started = time.perf_counter()
    frames = 0
    last_detections = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            stamp = time.perf_counter()
            raw = detector.detect(frame, search_box=target.search_box(stamp, frame))
            last_detections = target.update(raw, stamp, frame)
            view = cv2.resize(frame, (640, 480))
            view = draw_detections(view, last_detections, frame.shape[:2])
            frames += 1
            elapsed = max(1e-6, time.perf_counter() - started)
            cv2.putText(view, f'FPS {frames / elapsed:.1f}',
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2,
                        cv2.LINE_AA)
            if not last_detections:
                cv2.putText(view, 'SCANNING FOR DRONE', (15, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2,
                            cv2.LINE_AA)
            cv2.imshow(window, view)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
