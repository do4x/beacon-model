import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from beacon import webcam


class WebcamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.counter = Mock(name="counter")
        self.counter.name = "fixture_counter"
        self.counter.device = "cpu"

    def test_paces_estimates_and_releases_capture(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.capture.retrieve.return_value = True, frame
        self.counter.predict.return_value = np.array(((1, 2, 0.4), (3, 4, 0.8)))
        now = 0.0

        def grab_frame() -> bool:
            nonlocal now
            now += 0.25
            return True

        self.capture.grab.side_effect = grab_frame
        output = io.StringIO()
        with (
            patch.object(webcam.cv2, "VideoCapture", return_value=self.capture) as open_camera,
            patch.object(webcam.time, "monotonic", side_effect=lambda: now),
            redirect_stdout(output),
        ):
            webcam.run_webcam(2, self.counter, seconds=2.0)

        open_camera.assert_called_once_with(2)
        self.assertEqual(self.capture.grab.call_count, 8)
        self.assertEqual(self.capture.retrieve.call_count, 2)
        self.assertEqual(self.counter.predict.call_count, 2)
        self.assertEqual(output.getvalue().count("Local webcam estimate: 1.2 people in frame"), 2)
        self.capture.release.assert_called_once_with()

    def test_reports_camera_permission_or_device_failure(self) -> None:
        self.capture.isOpened.return_value = False
        output = io.StringIO()
        with (
            patch.object(webcam.cv2, "VideoCapture", return_value=self.capture),
            patch.object(webcam, "load_counter", return_value=self.counter),
            redirect_stderr(output),
        ):
            status = webcam.main(["--camera", "3"])

        self.assertEqual(status, 1)
        self.assertIn("Cannot open camera 3", output.getvalue())
        self.assertIn("camera privacy settings", output.getvalue())
        self.capture.release.assert_called_once_with()

    def test_ctrl_c_releases_capture(self) -> None:
        self.capture.grab.side_effect = KeyboardInterrupt
        output = io.StringIO()
        with (
            patch.object(webcam.cv2, "VideoCapture", return_value=self.capture),
            patch.object(webcam, "load_counter", return_value=self.counter),
            redirect_stdout(io.StringIO()),
            redirect_stderr(output),
        ):
            status = webcam.main([])

        self.assertEqual(status, 130)
        self.assertEqual(output.getvalue(), "Webcam stopped.\n")
        self.capture.release.assert_called_once_with()
