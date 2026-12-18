"""Landing estimation CLI. Simulation never opens cameras or sends data."""
import argparse
import json
import logging
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen
from http.client import HTTPException

import numpy as np

from cameras import Pairs
from trajectory import Tracker, G

EXAMPLE = Path(__file__).with_name('config.example.json')


def simulate(tracker):
    start = time.time_ns() - 200_000_000
    for i in range(7):
        t = i / 30
        stamp = start + round(t * 1e9)
        point = np.array([.4*t, -.2*t, 1.5 - .5*G*t*t])
        boxes = [[camera.project(point)] for camera in tracker.cameras]
        yield tracker.observe((stamp, stamp), boxes, stamp)


def detect(model, frames, confidence):
    results = model.predict(source=frames, conf=confidence, verbose=False)
    return [result.boxes.xywh[:, :2].cpu().numpy() for result in results]


def publish(result, url):
    body = json.dumps(result, allow_nan=False)
    print(body, flush=True)
    if url:
        request = Request(url, data=body.encode(), headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=.1):
                pass
        except (OSError, HTTPException) as error:
            logging.warning('POST failed, dropping prediction: %s', error)


def live(cfg, tracker, url):
    from ultralytics import YOLOWorld
    model = YOLOWorld(cfg['weights'])
    model.set_classes([cfg['target']])
    streams = Pairs(cfg)
    epoch = None
    while True:
        try:
            current, pair = streams.next_pair()
        except TimeoutError as error:
            tracker.reset()
            logging.warning('%s', error)
            publish(dict(valid=False, source_id=tracker.source, reason='no_pair',
                         reported_stamp_ns=time.time_ns()), url)
            continue
        if current != epoch:
            tracker.reset()
            epoch = current
        stamps, frames = zip(*pair)
        detections = detect(model, list(frames), cfg['confidence'])
        result = tracker.observe(stamps, detections, time.time_ns())
        publish(result, url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo', action='store_true')
    mode.add_argument('--config', type=Path)
    parser.add_argument('--stationary', action='store_true', help='C1 held at calibrated pose')
    parser.add_argument('--post', help='Jetson bridge URL for live mode')
    args = parser.parse_args()
    cfg = json.loads((args.config or EXAMPLE).read_text())
    if args.demo and args.post:
        parser.error('simulation cannot send predictions')
    if args.config and (cfg.get('calibrated') is not True or not args.stationary):
        parser.error('live mode requires calibration and --stationary')
    if (not math.isfinite(cfg['contact_z_m']) or not 0 < cfg['max_radius_m'] < math.inf
            or not 0 < cfg['confidence'] <= 1):
        parser.error('invalid geometry or confidence')
    tracker = Tracker(cfg)
    if args.demo:
        for result in simulate(tracker):
            publish(result, None)
    else:
        live(cfg, tracker, args.post)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
