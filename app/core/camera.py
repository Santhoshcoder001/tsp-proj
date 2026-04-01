"""Camera capture abstraction using OpenCV."""

from contextlib import contextmanager
from typing import Generator, Optional

import cv2
import numpy as np


class Camera:
    """Wraps OpenCV VideoCapture for frame acquisition."""

    def __init__(self, camera_id: int = 0) -> None:
        self._camera_id = camera_id
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the camera device."""
        self._cap = cv2.VideoCapture(self._camera_id)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {self._camera_id}"
            )

    def read(self) -> np.ndarray:
        """Read a single frame from the camera.

        Returns:
            BGR image as numpy array.

        Raises:
            RuntimeError: If frame cannot be grabbed.
        """
        if self._cap is None:
            raise RuntimeError("Camera is not open. Call open() first.")
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError("Failed to grab frame from camera")
        return frame

    def release(self) -> None:
        """Release the camera resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


@contextmanager
def open_camera(camera_id: int = 0) -> Generator[Camera, None, None]:
    """Context manager to open and auto-release a camera.

    Usage:
        with open_camera(0) as cam:
            frame = cam.read()
    """
    cam = Camera(camera_id)
    cam.open()
    try:
        yield cam
    finally:
        cam.release()
