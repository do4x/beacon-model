import unittest

import numpy as np

from beacon.geometry import GroundGrid, build_demo_grid


class GroundGridTests(unittest.TestCase):
    def test_demo_projection_preserves_count_mass_inside_frame(self):
        grid = build_demo_grid(1000, 600)
        samples = np.array(
            [[10, 590, 1.25], [30, 585, 0.75], [999, 1, 3.5], [1000, 0, 0.25], [-1, 300, 99]]
        )

        cells = {cell.cell_id: cell for cell in grid.project(samples)}

        self.assertTrue(grid.simulated)
        self.assertEqual(len(cells), 40)
        self.assertAlmostEqual(sum(cell.count for cell in cells.values()), 5.75)
        self.assertEqual(cells["r0c0"].count, 2.0)
        self.assertEqual(cells["r4c7"].count, 3.75)
        self.assertAlmostEqual(cells["r0c0"].density_per_m2, 0.08)

    def test_perspective_projection_uses_actual_partial_cell_area(self):
        camera = np.array([[16.0, 1.0, 100], [0.2, 9.0, 55], [0.01, 0.015, 1]])

        def image_of(points):
            image = points @ camera[:, :2].T + camera[:, 2]
            return image[:, :2] / image[:, 2:]

        corners = np.array([[0, 0], [12, 0], [12, 7], [0, 7]])
        check_ground = np.array([[2, 2], [11, 6]])
        calibration = dict(
            ground_size_m=(12, 7),
            cell_size_m=5,
            map_origin=(43, 28),
            check_image_points=image_of(check_ground),
            max_check_error_m=0.01,
        )
        grid = GroundGrid.from_correspondences(
            image_of(corners), corners, check_ground_points_m=check_ground, **calibration
        )

        sample = np.column_stack((image_of(np.array([[11.5, 6.8]])), [3.0]))
        cells = {cell.cell_id: cell for cell in grid.project(sample)}

        self.assertEqual(cells["r1c2"].area_m2, 4.0)
        self.assertAlmostEqual(cells["r1c2"].density_per_m2, 0.75)
        self.assertAlmostEqual(sum(cell.area_m2 for cell in cells.values()), 84.0)
        with self.assertRaisesRegex(ValueError, "held-out calibration error"):
            GroundGrid.from_correspondences(
                image_of(corners), corners, check_ground_points_m=check_ground + 1, **calibration
            )

    def test_empty_observation_is_zero_and_negative_counts_are_invalid(self):
        grid = build_demo_grid(1000, 600)

        self.assertTrue(all(cell.count == 0 for cell in grid.project(np.empty((0, 3)))))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            grid.project(np.array([[500, 300, -1]]))
