"""Intrinsics only. C1 USB Camera /dev/video4, C2 LifeCam /dev/video6."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMERAS = {4: ('c1', 'USB Camera: USB Camera'), 6: ('c2', 'LifeCam HD-5000')}
SIZE = (640, 480)
GRID = (9, 6)
BOARD = np.zeros((54, 3), np.float32)
BOARD[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * .025


def fit(views):
    pts = np.array(views, dtype=np.float32).reshape(-1, 54, 2)
    coverage = np.ptp(pts.reshape(-1, 2), axis=0) / SIZE
    if min(coverage) < .7:
        raise ValueError('Move the board to the edges')
    rms, k, d, rv, tv = cv2.calibrateCamera([BOARD]*len(pts), list(pts), SIZE, None, None)
    errors = []
    for image, r, t in zip(pts, rv, tv):
        predicted = cv2.projectPoints(BOARD, r, t, k, d)[0].reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum((predicted-image)**2, axis=1)))))
    if (not np.isfinite(k).all() or not np.isfinite(d).all() or not rms < 1
            or max(errors) > 1.5 or not .8 < k[0,0]/k[1,1] < 1.2
            or not 0 < k[0,2] < SIZE[0] or not 0 < k[1,2] < SIZE[1]):
        raise ValueError('Poor fit. Check flatness, focus and varied angles')
    return dict(size=SIZE, K=k.tolist(), D=d.ravel().tolist(), rms_px=rms,
                errors_px=errors, views=len(views))


def set_focus_control(control):
    subprocess.run(['v4l2-ctl', '-d', '/dev/video6', '--set-ctrl', control],
                   check=True, timeout=3)


def lock_focus(cap):
    value = int(cap.get(cv2.CAP_PROP_FOCUS))
    if not 0 <= value <= 40:
        raise RuntimeError('Focus unavailable')
    try:
        set_focus_control('focus_automatic_continuous=0')
        time.sleep(.4)
        if cap.get(cv2.CAP_PROP_AUTOFOCUS) != 0:
            raise RuntimeError('Autofocus is still enabled')
        if int(cap.get(cv2.CAP_PROP_FOCUS)) != value:
            set_focus_control(f'focus_absolute={value}')
        time.sleep(.3)
        if cap.get(cv2.CAP_PROP_AUTOFOCUS) != 0 or cap.get(cv2.CAP_PROP_FOCUS) != value:
            raise RuntimeError('Focus did not stabilize')
        return value
    except Exception:
        set_focus_control('focus_automatic_continuous=1')
        raise


def run(device):
    role, expected = CAMERAS[device]
    name = Path('/sys/class/video4linux/video%d/name' % device).read_text().strip()
    if expected not in name:
        raise SystemExit('Unexpected device: ' + name)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    views = []
    focus = None
    title = f'{role} /dev/video{device}'
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera busy or missing')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        while True:
            ok, image = cap.read()
            if not ok or image.shape[1::-1] != SIZE:
                raise RuntimeError('Expected 640x480 video')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(gray, GRID)
            if found:
                cv2.drawChessboardCorners(image, GRID, corners, True)
            locked = device == 4 or focus is not None
            message = 'SPACE: capture   U: undo   F: finish   Q: exit' if locked else 'Focus at working distance, then press L to lock'
            cv2.putText(image, message, (8, 22), 0, .57, (0,255,255), 2)
            cv2.putText(image, f'{len(views)}/20   Board: {found}', (8, 463), 0, .65, (0,255,255), 2)
            cv2.imshow(title, image)
            key = cv2.waitKey(10) & 255
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return
            if key == ord('l') and not locked:
                try:
                    focus = lock_focus(cap)
                    print('Focus locked:', focus, flush=True)
                except (OSError, subprocess.SubprocessError, RuntimeError, cv2.error, ValueError) as exc:
                    print('Focus lock failed:', exc, flush=True)
                    cv2.putText(image, 'Lock failed - retry L', (10, 240), 0, .8, (0,0,255), 2)
                    cv2.imshow(title, image)
                    cv2.waitKey(1200)
            if key == ord('u') and views:
                views.pop()
            if key == 32 and locked and found:
                if any(min(np.mean(np.linalg.norm(corners-p,axis=2)) for p in (v,v[::-1])) < 12
                       for v in views):
                    print('Change board position or angle', flush=True)
                    continue
                views.append(corners.copy())
            if key == ord('f') and len(views) >= 20:
                try:
                    result = fit(views)
                except ValueError as error:
                    print(error, flush=True)
                    continue
                result.update(device=device, camera=name, role=role, focus=focus,
                              corners_px=np.array(views).reshape(-1,54,2).tolist())
                path = ROOT / f'{role}_intrinsics_{time.time_ns()}.json'
                path.write_text(json.dumps(result, allow_nan=False))
                print(path, 'RMS px:', result['rms_px'], flush=True)
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('device', type=int, choices=[4,6])
    run(parser.parse_args().device)
