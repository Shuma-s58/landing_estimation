"""Stereo observations in metres, with home Z pointing up."""
import uuid
from collections import deque

import cv2
import numpy as np

G = 9.80665


class Camera:
    def __init__(self, params):
        self.size = tuple(params['size'])
        self.K = np.array(params['K'], dtype=float).reshape(3, 3)
        self.D = np.array(params['D'], dtype=float).reshape(5)
        self.R = np.array(params['R'], dtype=float).reshape(3, 3)
        self.C = np.array(params['center_m'], dtype=float).reshape(3)
        if (not all(np.isfinite(x).all() for x in (self.K, self.D, self.R, self.C))
                or not np.allclose(self.R @ self.R.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.R), 1)
                or min(self.K[0, 0], self.K[1, 1]) <= 0):
            raise ValueError('invalid calibration')
        self.P = np.column_stack((self.R, -self.R @ self.C))

    def ray(self, pixel):
        p = np.asarray(pixel, dtype=float).reshape(1, 1, 2)
        return cv2.undistortPoints(p, self.K, self.D).reshape(2, 1)

    def project(self, point):
        pixel, _ = cv2.projectPoints(point, self.R, -self.R @ self.C, self.K, self.D)
        return pixel.ravel()


def triangulate(cameras, pixels):
    a, b = cameras
    h = cv2.triangulatePoints(a.P, b.P, a.ray(pixels[0]), b.ray(pixels[1])).ravel()
    if abs(h[3]) < 1e-9:
        raise ValueError('degenerate_geometry')
    point = h[:3] / h[3]
    if not np.isfinite(point).all():
        raise ValueError('invalid_point')
    rays = [point - cam.C for cam in cameras]
    if np.linalg.norm(np.cross(*rays)) < .05 * np.prod(np.linalg.norm(rays, axis=1)):
        raise ValueError('small_parallax')
    for cam, pixel in zip(cameras, pixels):
        if (cam.R @ (point - cam.C))[2] <= 0 or np.linalg.norm(cam.project(point) - pixel) > 4:
            raise ValueError('inconsistent_views')
    return point


class Tracker:
    """One unambiguous target per view. Never bridge a broken track."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.cameras = [Camera(cfg[name]) for name in ('c1', 'c2')]
        self.history = deque(maxlen=40)
        self.source = uuid.uuid4().hex
        self.reset()

    def reset(self):
        self.history.clear()
        self.track = None
        self.previous = None

    def observe(self, stamps, detections, now):
        stamp = sum(stamps) // 2
        result = dict(valid=False, source_id=self.source, prediction_id=uuid.uuid4().hex,
                      frame_id='home', unit='m', observation_stamp_ns=stamp,
                      c1_stamp_ns=stamps[0], c2_stamp_ns=stamps[1])
        try:
            if min(stamps) < now - 250_000_000 or max(stamps) > now + 10_000_000:
                raise ValueError('stale_or_future')
            if abs(stamps[0] - stamps[1]) > 20_000_000:
                raise ValueError('unsynchronized')
            if len(detections) != 2 or any(len(view) != 1 for view in detections):
                raise ValueError('missing_or_ambiguous')
            pixels = np.asarray([view[0] for view in detections], dtype=float)
            if not np.isfinite(pixels).all():
                raise ValueError('invalid_pixel')
            point = triangulate(self.cameras, pixels)
            if self.history:
                dt = (stamp - self.history[-1][0]) / 1e9
                if (not 0 < dt <= .15 or any(t <= p for t, p in zip(stamps, self.previous))
                        or np.linalg.norm(point - self.history[-1][1]) > .05 + 15 * dt):
                    raise ValueError('track_discontinuity')
            else:
                self.track = uuid.uuid4().hex
            self.previous = stamps
            self.history.append((stamp, point))
            while stamp - self.history[0][0] > 400_000_000:
                self.history.popleft()
            result.update(track_id=self.track, samples=len(self.history))
            result.update(self.fit(stamp, now))
        except ValueError as exc:
            self.reset()
            result['reason'] = str(exc)
        return result

    def fit(self, stamp, now):
        t = np.array([(s - stamp) / 1e9 for s, _ in self.history])
        if len(t) < 5 or -t[0] < .1:
            return dict(reason='collecting')
        xyz = np.stack([p for _, p in self.history])
        xyz[:, 2] += .5 * G * t ** 2
        design = np.column_stack((np.ones_like(t), t))
        p, v = np.linalg.lstsq(design, xyz, rcond=None)[0]
        residual = np.linalg.norm(xyz - design @ np.stack((p, v)), axis=1)
        if max(residual) > .04:
            raise ValueError('poor_fit')
        height = p[2] - self.cfg['contact_z_m']
        if height <= 0:
            raise ValueError('already_landed')
        dt = (v[2] + np.sqrt(v[2]**2 + 2 * G * height)) / G
        landing = stamp + round(float(dt) * 1e9)
        xy = p[:2] + v[:2] * dt
        if not np.isfinite(xy).all() or landing <= now or dt > 2:
            raise ValueError('outside_time_window')
        if np.linalg.norm(xy) > self.cfg['max_radius_m']:
            return dict(reason='outside_home_radius')
        return dict(valid=True, x_m=float(xy[0]), y_m=float(xy[1]),
                    landing_stamp_ns=landing, max_error_m=float(max(residual)))
