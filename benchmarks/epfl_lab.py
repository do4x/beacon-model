"""Score Beacon and an off-the-shelf sparse detector on two calibrated EPFL views."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

from beacon.counting import load_counter
from beacon.counting_assets import _download

CACHE = Path('.cache/beacon')
DATA = CACHE / 'epfl-lab'
VIDEOS = 'https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/'
LABELS = 'https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/'
ASSETS = {
    '6p-c0.avi': (VIDEOS + '6p-c0.avi', '0ea883222b6518a321d081b2e5570c0b02d568b5cc7cb70b6b72d4af8d50d8a9'),
    '6p-c1.avi': (VIDEOS + '6p-c1.avi', '17e497340d92291793649dd378923c717eb2f7a0a419419041d9d9415f8b534f'),
    'calibration-6p.txt': (LABELS + 'calibration-6p.txt', '999ce35ba279dc396ace18cbfd39cc49a490e77fc3b3dcb4fb24ef3fc66a919c'),
    'gt_lab_6p.txt': (LABELS + 'gt_lab_6p.txt', 'c68c518f27fff7131b41ba5e0a597b0255a6362edfcb31e4cba28e942a882733'),
    'ssdlite.pth': ('https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth', 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'),
}
TOP_VIEW_SIZE = np.array([358.0, 360.0])  # EPFL top-view coordinates


def reference_counts():
    lines = (DATA / 'gt_lab_6p.txt').read_text().splitlines()
    frame_count, people, columns, rows, step, first, last = map(int, lines[1].split())
    labels = np.loadtxt(lines[2:], dtype=int)
    if labels.shape != (frame_count, people):
        raise ValueError('Ground-truth dimensions disagree with the EPFL header')
    reference = {}
    for frame in range(first, last + 1, step):
        positions = labels[frame]
        if -1 in positions:  # undefined annotation; -2 means known to be outside
            continue
        positions = positions[positions >= 0]
        col = (positions % columns + 0.5) >= columns / 2
        row = (positions // columns + 0.5) >= rows / 2
        reference[frame] = np.bincount(2 * row + col, minlength=4)
    return reference


def homography(camera, plane):
    lines = (DATA / 'calibration-6p.txt').read_text().splitlines()
    start = lines.index(f'# Camera {camera}')
    matrix = lines.index(f'# {plane} plane homography', start) + 1
    return np.loadtxt(lines[matrix:matrix + 3])


def quadrant_counts(samples, transform):
    if len(samples) == 0:
        return np.zeros(4)
    xy = cv2.perspectiveTransform(samples[:, None, :2].astype(np.float64), transform)[:, 0]
    inside = ((xy >= 0) & (xy < TOP_VIEW_SIZE)).all(axis=1)
    east, south = (xy[inside] >= TOP_VIEW_SIZE / 2).T
    return np.bincount(2 * south + east, weights=samples[inside, 2], minlength=4)


@torch.inference_mode()
def detect_feet(model, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    detection = model([torch.from_numpy(rgb).permute(2, 0, 1).float() / 255])[0]
    keep = (detection['labels'] == 1) & (detection['scores'] >= 0.5)
    boxes = detection['boxes'][keep].numpy()
    return np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], np.ones(len(boxes))))


def score(name, maps, reference):
    estimates = np.asarray(maps)
    total = estimates.sum(axis=1)
    mae = np.abs(total - reference.sum(axis=1)).mean()
    # A matched-count control asks whether estimated locations add information.
    uniform_mae = np.abs(total[:, None] / 4 - reference).mean()
    spatial_mae = np.abs(estimates - reference).mean()
    print(f'{name:17s} | {total.mean():9.3f} | {mae:9.3f} | {spatial_mae:12.3f} | {uniform_mae:11.3f}')


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        _download(DATA / name, url, 120_000_000, digest)
    counter = load_counter(CACHE, 'cpu')
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None).eval()
    detector.load_state_dict(torch.load(DATA / 'ssdlite.pth', map_location='cpu', weights_only=True))
    reference = reference_counts()
    truth = np.stack(list(reference.values()))
    print(f'{len(reference)} fully labeled instants; mean area count {truth.sum(axis=1).mean():.3f}')
    print('Camera and method | mean count | count MAE | quadrant MAE | uniform MAE')
    views = []
    for camera in (0, 1):
        head = homography(camera, 'Head')
        floor = homography(camera, 'Ground')
        video = cv2.VideoCapture(str(DATA / f'6p-c{camera}.avi'))
        predictions = {'ZIP head': [], 'ZIP floor': [], 'SSDLite feet': []}
        try:
            for frame in reference:
                if not video.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise RuntimeError(f'Cannot seek camera {camera} to frame {frame}')
                ok, image = video.read()
                if not ok or image.shape[:2] != (288, 360):
                    raise RuntimeError(f'Cannot decode original frame {frame} from camera {camera}')
                samples = counter.predict(image)
                predictions['ZIP head'].append(quadrant_counts(samples, head))
                predictions['ZIP floor'].append(quadrant_counts(samples, floor))
                predictions['SSDLite feet'].append(quadrant_counts(detect_feet(detector, image), floor))
        finally:
            video.release()
        for name, maps in predictions.items():
            score(f'C{camera} {name}', maps, truth)
        views.append(predictions)

    # These are benchmark-only controls for overlapping views of the same floor.
    # The per-camera rows above also give the result of removing the other view.
    for name in ('ZIP head', 'SSDLite feet'):
        paired = np.array([view[name] for view in views])
        score(f'Mean {name}', paired.mean(axis=0), truth)
        score(f'Sum {name}', paired.sum(axis=0), truth)


if __name__ == '__main__':
    main()
