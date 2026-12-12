"""Project image count samples onto a rectangular, observable ground region."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np


EARTH_RADIUS_M = 6_371_008.8
BOUNDARY_TOLERANCE_M = 1e-7


@dataclass(frozen=True)
class CellDensity:
    cell_id: str
    latitude: float
    longitude: float
    count: float
    area_m2: float

    @property
    def density_per_m2(self) -> float:
        return self.count / self.area_m2


def _points(values: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite x/y pairs")
    return points


def _axis_edges(length: float, cell_size: float) -> np.ndarray:
    edges = np.arange(0.0, length, cell_size, dtype=np.float64)
    if len(edges) > 1 and math.isclose(edges[-1], length, rel_tol=1e-12):
        edges = edges[:-1]
    return np.append(edges, length)


def _map_coordinates(homography: np.ndarray, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Evaluate this tiny product directly. Apple Silicon matmul can report
    # spurious floating-point warnings after PyTorch inference.
    x = pixels[:, :1]
    y = pixels[:, 1:]
    homogeneous = x * homography[:, 0] + y * homography[:, 1] + homography[:, 2]
    scale = homogeneous[:, 2]
    ground = np.full((len(pixels), 2), np.nan)
    np.divide(homogeneous[:, :2], scale[:, None], out=ground, where=scale[:, None] != 0)
    return ground, scale


@dataclass(frozen=True)
class GroundGrid:
    """An east/north grid covering a rectangle on one calibrated ground plane.

    The region begins at local (0, 0). The caller supplies dimensions for the
    visible walkable rectangle. Ground outside that region is unavailable.
    """

    simulated: bool
    _homography: np.ndarray
    _projection_sign: float
    _east_edges: np.ndarray
    _north_edges: np.ndarray
    _cells: tuple[CellDensity, ...]

    @classmethod
    def from_correspondences(
        cls,
        image_points: np.ndarray,
        ground_points_m: np.ndarray,
        *,
        ground_size_m: tuple[float, float],
        cell_size_m: float,
        map_origin: tuple[float, float],
        simulated: bool = False,
        check_image_points: np.ndarray | None = None,
        check_ground_points_m: np.ndarray | None = None,
        max_check_error_m: float = 1.0,
    ) -> GroundGrid:
        """Fit image pixels to metric ground points, with optional held-out checks.

        ``map_origin`` is (latitude, longitude) at local (0, 0), in degrees.
        Use distributed correspondences on the walkable plane and separate
        landmarks to check the fit before using a measured calibration.
        """

        pixels = _points(image_points, "image_points")
        ground = _points(ground_points_m, "ground_points_m")
        if len(pixels) < 4 or pixels.shape != ground.shape:
            raise ValueError("a homography requires at least four matching point pairs")
        width, depth = ground_size_m
        if not all(math.isfinite(value) and value > 0 for value in (width, depth, cell_size_m)):
            raise ValueError("ground dimensions and cell size must be finite and positive")
        latitude, longitude = map_origin
        if not (-90 < latitude < 90 and -180 <= longitude <= 180):
            raise ValueError("map origin must be a valid nonpolar latitude/longitude")

        homography, _ = cv2.findHomography(pixels, ground)
        if homography is None or not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) < 3:
            raise ValueError("calibration points do not determine an invertible homography")

        corners = np.array([[0, 0], [width, 0], [width, depth], [0, depth]])
        _, corner_scales = _map_coordinates(np.linalg.inv(homography), corners)
        signs = np.sign(corner_scales)
        projection_sign = float(signs[0])
        if not projection_sign or np.any(signs != projection_sign):
            raise ValueError("the calibrated ground region crosses the camera horizon")

        if (check_image_points is None) != (check_ground_points_m is None):
            raise ValueError("both held-out image and ground points are required for calibration checks")
        if check_image_points is not None:
            check_pixels = _points(check_image_points, "check_image_points")
            check_ground = _points(check_ground_points_m, "check_ground_points_m")
            if not len(check_pixels) or check_pixels.shape != check_ground.shape:
                raise ValueError("calibration check requires matching held-out point pairs")
            if not math.isfinite(max_check_error_m) or max_check_error_m <= 0:
                raise ValueError("calibration check tolerance must be finite and positive")
            estimated, scales = _map_coordinates(homography, check_pixels)
            errors_m = np.linalg.norm(estimated - check_ground, axis=1)
            if (
                not np.isfinite(errors_m).all()
                or np.any(np.sign(scales) != projection_sign)
                or float(errors_m.max()) > max_check_error_m
            ):
                raise ValueError(f"held-out calibration error exceeds {max_check_error_m:g} m")

        east_edges = _axis_edges(width, cell_size_m)
        north_edges = _axis_edges(depth, cell_size_m)
        longitude_radius = EARTH_RADIUS_M * math.cos(math.radians(latitude))
        cells = []
        for row, (south, north) in enumerate(zip(north_edges, north_edges[1:])):
            for column, (west, east) in enumerate(zip(east_edges, east_edges[1:])):
                center_latitude = latitude + math.degrees((south + north) / (2 * EARTH_RADIUS_M))
                center_longitude = longitude + math.degrees((west + east) / (2 * longitude_radius))
                cells.append(
                    CellDensity(
                        cell_id=f"r{row}c{column}",
                        latitude=center_latitude,
                        longitude=(center_longitude + 180) % 360 - 180,
                        count=0.0,
                        area_m2=float((east - west) * (north - south)),
                    )
                )
        return cls(simulated, homography, projection_sign, east_edges, north_edges, tuple(cells))

    def project(self, samples: np.ndarray) -> tuple[CellDensity, ...]:
        """Sum each sample's expected people into the cell containing its center.

        Inputs are original-frame ``(pixel_x, pixel_y, count_mass)`` rows.
        This keeps fractional block counts and conserves mass inside the ROI.
        Block centers approximate the distribution within each image block.
        """

        observations = np.asarray(samples, dtype=np.float64)
        if (
            observations.ndim != 2
            or observations.shape[1] != 3
            or not np.isfinite(observations).all()
            or np.any(observations[:, 2] < 0)
        ):
            raise ValueError("samples must be finite x/y/count triples with nonnegative counts")

        mapped, scales = _map_coordinates(self._homography, observations[:, :2])
        width = self._east_edges[-1]
        depth = self._north_edges[-1]
        inside = (
            (np.sign(scales) == self._projection_sign)
            & (mapped[:, 0] >= -BOUNDARY_TOLERANCE_M)
            & (mapped[:, 0] <= width + BOUNDARY_TOLERANCE_M)
            & (mapped[:, 1] >= -BOUNDARY_TOLERANCE_M)
            & (mapped[:, 1] <= depth + BOUNDARY_TOLERANCE_M)
        )
        east, north = mapped[inside].T
        column_count = len(self._east_edges) - 1
        row_count = len(self._north_edges) - 1
        columns = np.clip(np.searchsorted(self._east_edges, east, side="right") - 1, 0, column_count - 1)
        rows = np.clip(np.searchsorted(self._north_edges, north, side="right") - 1, 0, row_count - 1)
        counts = np.bincount(rows * column_count + columns, weights=observations[inside, 2], minlength=len(self._cells))
        return tuple(replace(cell, count=float(count)) for cell, count in zip(self._cells, counts))


def build_demo_grid(frame_width: int, frame_height: int) -> GroundGrid:
    """Map the full frame onto a simulated 40 m × 25 m walkable rectangle.

    The coordinates only place the replay on a demo map. CroHD does not
    supply surveyed ground dimensions for this transform.
    """

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    image = np.array([[0, 0], [frame_width, 0], [frame_width, frame_height], [0, frame_height]])
    ground_m = np.array([[0, 25], [40, 25], [40, 0], [0, 0]])
    return GroundGrid.from_correspondences(
        image,
        ground_m,
        ground_size_m=(40.0, 25.0),
        cell_size_m=5.0,
        map_origin=(43.93040, 28.61790),
        simulated=True,
    )
