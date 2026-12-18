"""Landing estimation CLI. Simulation never opens cameras or sends data."""
import argparse
import json
from ipaddress import IPv4Address
from urllib.parse import urljoin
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


def ready(url, result):
    with urlopen(urljoin(url, '/ready'), timeout=.1) as response:
        status = json.loads(response.read(4096))
    now = time.time_ns()
    distance = math.hypot(result['x_m'], result['y_m'])
    return (status['ready'] is True
            and 0 <= now - result['observation_stamp_ns'] <= 250_000_000
            and distance <= status['radius_m']
            and result['landing_stamp_ns'] - now >= 1e9 * (
                status['delay_s'] + distance / status['speed_mps']))


def publish(result, url):
    if result.get('valid') is not True or result.get('direction') != 'inbound':
        return
    body = json.dumps(result, allow_nan=False)
    print(body, flush=True)
    if url:
        request = Request(url, data=body.encode(), headers={'Content-Type': 'application/json'})
        try:
            if not ready(url, result):
                return
            with urlopen(request, timeout=.1):
                pass
        except (OSError, HTTPException, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo', action='store_true')
    mode.add_argument('--config', type=Path)
    parser.add_argument('--stationary', action='store_true', help='C1 held at calibrated pose')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--post', help='Jetson bridge URL for live mode')
    output.add_argument('--no-post', action='store_true', help='Print predictions only')
    args = parser.parse_args()
    config = EXAMPLE if args.demo else args.config or EXAMPLE.with_name('config.json')
    try:
        cfg = json.loads(config.read_text())
        if not isinstance(cfg, dict):
            raise ValueError('expected JSON object')
        if args.demo and args.post:
            parser.error('simulation cannot send predictions')
        if not args.demo:
            if cfg.get('calibrated') is not True:
                parser.error('live mode requires calibration')
            if not args.stationary and cfg.get('stationary') is not True:
                parser.error('confirm calibrated stationary pose with --stationary or config.json')
            network = Path.home() / '.config' / 'robot_network.json'
            if network.exists():
                jetson = IPv4Address(json.loads(network.read_text())['jetson_ip'])
                if not cfg.get('c1_url') or 'JETSON_IP' in cfg['c1_url']:
                    cfg['c1_url'] = f'http://{jetson}:8000/video'
                if args.post is None and not args.no_post and cfg.get('post_to_jetson') is True:
                    args.post = f'http://{jetson}:8100/landing'
            elif cfg.get('post_to_jetson') is True and not (args.post or args.no_post):
                parser.error(f'missing {network} for Jetson POST')
            if not cfg.get('c1_url') or 'JETSON_IP' in cfg['c1_url']:
                parser.error('set jetson_ip or c1_url')
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(f'check config.json and robot_network.json: {exc}')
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
