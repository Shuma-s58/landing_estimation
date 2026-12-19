import unittest
from unittest.mock import Mock, patch
import cv2
from cameras import c2_device, restore_focus


class FocusTest(unittest.TestCase):
    @patch('cameras.Path.glob')
    def test_usb_number_changes_and_duplicates(self, devices):
        cfg = {'c2_device': 6, 'c2': {'model': 'LifeCam HD-5000', 'focus': 9}}
        camera = Mock()
        camera.name = 'video12'
        values = {'name': 'Microsoft LifeCam HD-5000', 'index': '0'}
        camera.__truediv__ = Mock(side_effect=lambda name: Mock(read_text=lambda: values[name]))
        devices.return_value = [camera]
        self.assertEqual(c2_device(cfg), 12)
        for matches in ([], [camera, camera]):
            devices.return_value = matches
            with self.assertRaises(OSError):
                c2_device(cfg)

    @patch('cameras.time.sleep')
    def test_focus_readback(self, sleep):
        cap = Mock()
        state = {cv2.CAP_PROP_AUTOFOCUS: 1, cv2.CAP_PROP_FOCUS: 15}
        cap.set.side_effect = state.__setitem__
        cap.get.side_effect = state.get
        restore_focus(cap, 9)
        self.assertEqual(state[cv2.CAP_PROP_AUTOFOCUS], 0)
        self.assertEqual(state[cv2.CAP_PROP_FOCUS], 9)
        cap.set.side_effect = None
        state[cv2.CAP_PROP_FOCUS] = 12
        with self.assertRaises(OSError):
            restore_focus(cap, 9)
