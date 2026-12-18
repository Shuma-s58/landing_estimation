import json
import math
import threading
import unittest
from collections import deque
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np

from cameras import Pairs, remote
from main import EXAMPLE, simulate, publish
from trajectory import Tracker, G


class LandingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(EXAMPLE.read_text())
        self.tracker = Tracker(self.cfg)
        self.point = np.array([.1, .2, 1.])
        self.boxes = [[c.project(self.point)] for c in self.tracker.cameras]
        self.t = 2_000_000_000

    def test_ballistic(self):
        results = list(simulate(self.tracker))
        self.assertTrue(all(not r['valid'] for r in results[:4]))
        self.assertEqual(len(set(r['track_id'] for r in results)), 1)
        result = results[-1]
        self.assertTrue(result['valid'])
        duration = math.sqrt(3 / G)
        self.assertAlmostEqual(result['x_m'], duration * .4)
        self.assertAlmostEqual(result['y_m'], duration * -.2)
        self.assertAlmostEqual((result['landing_stamp_ns'] -
                                results[0]['observation_stamp_ns']) / 1e9, duration)

    def test_out_of_range(self):
        self.cfg['max_radius_m'] = .1
        self.assertEqual(list(simulate(self.tracker))[-1]['reason'], 'outside_home_radius')

    def test_timestamps(self):
        for dt, age, reason in [(25, 30, 'unsynchronized'), (0, 300, 'stale_or_future'),
                                (0, -50, 'stale_or_future')]:
            result = self.tracker.observe((self.t, self.t + dt*10**6), self.boxes,
                                          self.t + age*10**6)
            self.assertEqual(result['reason'], reason)

    def test_ambiguous_breaks_track(self):
        stamps = (self.t, self.t)
        first = self.tracker.observe(stamps, self.boxes, self.t)
        for n in (0, 2):
            bad = self.tracker.observe(stamps, [self.boxes[0]*n, self.boxes[1]], self.t)
            self.assertEqual(bad['reason'], 'missing_or_ambiguous')
        self.assertNotEqual(first['track_id'], self.tracker.observe(stamps, self.boxes, self.t)['track_id'])

    def test_repeated_frame(self):
        self.tracker.observe((self.t, self.t), self.boxes, self.t)
        r = self.tracker.observe((self.t, self.t), self.boxes, self.t)
        self.assertEqual(r['reason'], 'track_discontinuity')

    def test_pairing(self):
        streams = Pairs.__new__(Pairs)
        streams.epoch = 0
        streams.condition = threading.Condition()
        streams.queues = [deque([(1, 'old'), (self.t, 'a')]),
                          deque([(self.t-1, 'b'), (self.t+30_000_000, 'later')])]
        _, pair = streams.next_pair()
        self.assertEqual([x[1] for x in pair], ['a', 'b'])
        self.assertEqual(len(streams.queues[1]), 1)

    @patch('cameras.urlopen')
    def test_mjpeg(self, get):
        jpeg = cv2.imencode('.jpg', np.zeros((32, 32, 3), np.uint8))[1].tobytes()
        raw = ('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n'
               'X-Frame-Id: 4\r\nX-Capture-Stamp-Ns: 123\r\n\r\n').format(len(jpeg))
        response = get.return_value.__enter__.return_value
        response.headers.get_boundary.return_value = 'frame'
        stream = BytesIO(raw.encode()+jpeg)
        response.read = stream.read
        response.readline = stream.readline
        stamp, image = next(remote(self.cfg))
        self.assertEqual(stamp, 123)
        self.assertEqual(image.shape, (32, 32, 3))

    @patch('builtins.print')
    @patch('main.urlopen')
    def test_post(self, send, output):
        send.return_value.__enter__.return_value.read.return_value = (
            b'{"ready":true,"radius_m":0.5,"speed_mps":1.0,"delay_s":0}')
        result = list(simulate(self.tracker))[-1]
        publish(result, 'http://localhost/landing')
        request = send.call_args[0][0]
        self.assertEqual(request.get_method(), 'POST')
        self.assertEqual(json.loads(request.data), result)

    def flight(self, ys):
        for i, y in enumerate(ys):
            t = i * .03
            point = np.array([0., y, 1.5 - .5*G*t*t])
            stamp = self.t + i * 30_000_000
            views = [[c.project(point)] for c in self.tracker.cameras]
            yield self.tracker.observe((stamp, stamp), views, stamp)

    def test_reversal(self):
        self.tracker.require_outbound = True
        results = list(self.flight([-.03, -.02, -.01, 0., -.01, -.02, -.03, -.04, -.05, -.06]))
        self.assertFalse(any(r['valid'] for r in results[:8]))
        self.assertTrue(results[8]['valid'])
        self.assertEqual(results[8]['samples'], 5)
        self.assertEqual(results[8]['return_id'], results[9]['return_id'])
        self.assertAlmostEqual(results[9]['vy_mps'], -1/3)
        self.assertAlmostEqual(results[9]['y_m'], -(math.sqrt(3/G)-.09)/3)

    def test_direction_and_boundary(self):
        for ys in ([-.1+i*.01 for i in range(7)], [.001, 0]*4,
                   [.4-i*.01 for i in range(7)], [0, -.01, -.02, -.01, 0, -.01, -.02]):
            self.tracker.reset()
            self.assertFalse(any(r['valid'] for r in self.flight(ys)))
        self.tracker.require_outbound = True
        self.tracker.reset()
        self.assertFalse(any(r['valid'] for r in simulate(self.tracker)))

    @patch('builtins.print')
    @patch('main.urlopen')
    def test_silent_until_return(self, send, output):
        for result in self.flight([-.1+i*.01 for i in range(7)]):
            publish(result, 'http://localhost/landing')
        send.assert_not_called()
        output.assert_not_called()
        self.tracker.reset()
        send.return_value.__enter__.return_value.read.return_value = b'{"ready":false}'
        publish(list(simulate(self.tracker))[-1], 'http://localhost/landing')
        send.assert_called_once_with('http://localhost/ready', timeout=.1)
