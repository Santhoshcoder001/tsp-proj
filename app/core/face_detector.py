"""Face detection using dlib or OpenCV."""

from typing import List, Tuple

import cv2
import dlib
import numpy as np

from app import config


class FaceDetector:
    """Detects faces in images using dlib's HOG or CNN detector."""

    def __init__(self, method: str = config.DETECTION_METHOD) -> None:
        if method == "cnn":
            cnn_model_path = str(config.MODELS_DIR / "mmod_human_face_detector.dat")
            self._detector = dlib.cnn_face_detection_model_v1(cnn_model_path)
        else:
            self._detector = dlib.get_frontal_face_detector()
        self._method = method

    def detect(self, image: np.ndarray) -> List[dlib.rectangle]:
        """Detect faces in a BGR image.

        Args:
            image: BGR image as numpy array (H, W, 3).

        Returns:
            List of dlib.rectangle bounding boxes for detected faces.
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = self._detector(rgb, 1)

        if self._method == "cnn":
            return [d.rect for d in detections]
        return list(detections)

    def detect_largest(self, image: np.ndarray) -> dlib.rectangle | None:
        """Return the largest detected face, or None if no face found."""
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda r: r.width() * r.height())

    @staticmethod
    def to_bbox(rect: dlib.rectangle) -> Tuple[int, int, int, int]:
        """Convert dlib rectangle to (x, y, w, h) tuple."""
        return (
            rect.left(),
            rect.top(),
            rect.right() - rect.left(),
            rect.bottom() - rect.top(),
        )
