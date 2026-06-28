"""Vision tracking, depth estimation, and 3D Kalman kinematics modules."""

from spatializer.vision.depth_proxy import (
    estimate_depth_from_width,
    focal_length_px,
    pinhole_project_to_3d,
)
from spatializer.vision.kinematics import (
    KalmanFilter3D,
    TrajectorySample,
    extract_smooth_trajectory,
    resample_trajectory_to_blocks,
)
from spatializer.vision.tracker import Detection, ObjectTracker

__all__ = [
    "Detection",
    "KalmanFilter3D",
    "ObjectTracker",
    "TrajectorySample",
    "estimate_depth_from_width",
    "extract_smooth_trajectory",
    "focal_length_px",
    "pinhole_project_to_3d",
    "resample_trajectory_to_blocks",
]
