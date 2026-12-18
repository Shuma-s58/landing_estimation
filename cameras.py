"""Timestamped MJPEG and local USB input with bounded pairing queues."""
import logging
import threading
import time
from collections import deque
from http.client import HTTPException, parse_headers
from urllib.request import urlopen

import cv2
import numpy as np


def remote(cfg):
    with urlopen(cfg['c1_url'], timeout=3) as response:
        boundary = ('--' + response.headers.get_boundary('frame')).encode('ascii')
        while True:
            line = response.readline(1024)
            if not line:
                raise EOFError('C1 disconnected')
            if line.strip() != boundary:
                continue
            headers = parse_headers(response)
            stamp = int(headers.get('X-Capture-Stamp-Ns', ''))
            seq = int(headers.get('X-Frame-Id', ''))
            size = int(headers.get('Content-Length', ''))
            if not 0 < size <= 8388608 or stamp <= 0 or seq < 0:
                raise ValueError('invalid C1 metadata')
            raw = response.read(size)
            if len(raw) != size:
                raise EOFError('short JPEG')
            yield stamp, cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def local(cfg):
    cap = cv2.VideoCapture(cfg['c2_device'])
    try:
        width, height = cfg['c2']['size']
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while True:
            ok, frame = cap.read()
            stamp = time.time_ns()
            if not ok:
                raise OSError('C2 read failed')
            yield stamp, frame
    finally:
        cap.release()


class Pairs:
    def __init__(self, cfg):
        self.queues = [deque(maxlen=8), deque(maxlen=8)]
        self.condition = threading.Condition()
        self.epoch = 0
        for index, reader in enumerate((remote, local)):
            threading.Thread(target=self.read, args=(index, reader, cfg), daemon=True).start()

    def read(self, index, reader, cfg):
        size = cfg[('c1', 'c2')[index]]['size']
        while True:
            try:
                for stamp, frame in reader(cfg):
                    if frame is None or list(frame.shape[1::-1]) != size:
                        raise ValueError('image does not match calibration')
                    with self.condition:
                        self.queues[index].append((stamp, frame))
                        self.condition.notify()
            except (OSError, HTTPException, EOFError, ValueError, cv2.error) as error:
                logging.warning('C%d reconnect: %s', index + 1, error)
                with self.condition:
                    self.epoch += 1
                    for queue in self.queues:
                        queue.clear()
                time.sleep(.5)

    def next_pair(self):
        deadline = time.monotonic() + .5
        with self.condition:
            while time.monotonic() < deadline:
                a, b = self.queues
                for i in reversed(range(len(a))):
                    if not b:
                        break
                    j = min(range(len(b)), key=lambda k: abs(a[i][0] - b[k][0]))
                    if abs(a[i][0] - b[j][0]) <= 20_000_000:
                        pair = a[i], b[j]
                        for queue, last in ((a, i), (b, j)):
                            for _ in range(last + 1):
                                queue.popleft()
                        return self.epoch, pair
                self.condition.wait(max(0, deadline - time.monotonic()))
        raise TimeoutError('no synchronized pair')
