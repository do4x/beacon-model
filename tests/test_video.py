import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from beacon import video


class VideoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = Mock(name="counter")
        self.counter.name = "fixture_counter"
        self.counter.device = "cpu"
        self.counter.predict.return_value = np.array(((1, 2, 0.5), (3, 4, 1.0)))

    def test_downscale_keeps_aspect_and_skips_small_frames(self) -> None:
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        self.assertEqual(video.downscale(frame, 1920).shape, (1080, 1920, 3))
        small = np.zeros((540, 960, 3), dtype=np.uint8)
        self.assertIs(video.downscale(small, 1920), small)
        self.assertIs(video.downscale(frame, None), frame)

    def test_samples_requested_rate_and_writes_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
            self.assertTrue(writer.isOpened())
            for _ in range(30):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()

            csv_path = Path(directory) / "counts.csv"
            with redirect_stdout(io.StringIO()) as output:
                results = video.run_video(path, self.counter, sample_fps=2.0, csv_path=csv_path)

            self.assertEqual([index for index, _, _ in results], [0, 5, 10, 15, 20, 25])
            self.assertEqual([count for _, _, count in results], [1.5] * 6)
            self.assertIn("6 frames | mean 1.5", output.getvalue())
            self.assertEqual(len(csv_path.read_text(encoding="utf-8").splitlines()), 7)

    def test_rejects_missing_file(self) -> None:
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            with unittest.mock.patch("sys.stderr", io.StringIO()):
                video.main(["--video", "does-not-exist.mp4"])


if __name__ == "__main__":
    unittest.main()
