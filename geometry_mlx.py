import numpy as np
import cv2
import mlx.core as mx


class MLXViewTransformer:
    def __init__(self, source: list, target_length_meters: float):
        # cpu
        source_pts = np.array(source, dtype=np.float32)

        target_pts = np.array(
            [[0, 0], [10, 0], [10, target_length_meters], [0, target_length_meters]],
            dtype=np.float32,
        )

        m_numpy = cv2.getPerspectiveTransform(source_pts, target_pts)

        # move 3x3 homography matrix to mlx array
        self.m_mlx = mx.array(m_numpy)

    def transform_points(self, points_np: np.ndarray) -> np.ndarray:
        """
        takes raw bounding box points, move them to mlx for mat mul and returns them
        """
        if len(points_np) == 0:
            return np.array([])

        N = points_np.shape[0]
        points_mlx = mx.array(points_np, dtype=mx.float32)

        ones = mx.ones((N, 1), dtype=mx.float32)

        points_homog = mx.concatenate([points_mlx, ones], axis=1)  # (N, 3)

        tranformed_homog = points_homog @ self.m_mlx.T

        w = tranformed_homog[:, 2:3]

        xy_tranformed = tranformed_homog[:, 0:2] / w
        return np.array(xy_tranformed)


class MLXGeometryEngine:
    def __init__(self, focal_length: float = 1200.0, avg_car_width_m: float = 1.8):
        """
        foal_length: ~1000-1200 is standard for 1080p
        """
        self.focal = mx.array(focal_length)
        self.real_width = mx.array(avg_car_width_m)

    def calculate_depth_and_position(self, boxes_xyxy_np: np.ndarray) -> tuple:
        """
        Returns (DIstances, Lateral_Positions) in meters.
        """
        if len(boxes_xyxy_np) == 0:
            return np.array([]), np.array([])

        boxes = mx.array(boxes_xyxy_np)

        pixel_widths = boxes[:, 2] - boxes[:, 0]
        pixel_widths = mx.maximum(pixel_widths, 1.0)  # for div by zero

        distances_m = (self.real_width * self.focal) / pixel_widths

        pixel_centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
        # Test stream in 2560 x 1440 but in general feeds are 1080p
        image_center_x = 2560 / 2

        offset_px = pixel_centers_x - image_center_x

        lateral_m = (offset_px * distances_m) / self.focal

        return np.array(distances_m), np.array(lateral_m)
