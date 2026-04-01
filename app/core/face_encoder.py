"""Face encoding using FaceNet to produce 128-d embeddings."""

from typing import Optional

import cv2
import dlib
import numpy as np

from app import config


class FaceEncoder:
    """Generates 128-dimensional face embeddings using dlib's face recognition model."""

    def __init__(
        self,
        shape_predictor_path: str = str(config.SHAPE_PREDICTOR_PATH),
        recognition_model_path: Optional[str] = None,
    ) -> None:
        self._shape_predictor = dlib.shape_predictor(shape_predictor_path)

        if recognition_model_path is None:
            recognition_model_path = str(
                config.MODELS_DIR / "dlib_face_recognition_resnet_model_v1.dat"
            )
        self._face_rec_model = dlib.face_recognition_model_v1(recognition_model_path)

    def get_landmarks(
        self, image: np.ndarray, face_rect: dlib.rectangle
    ) -> dlib.full_object_detection:
        """Compute 68 facial landmarks for alignment.

        Args:
            image: RGB image as numpy array.
            face_rect: dlib rectangle of the detected face.

        Returns:
            68-point landmark detection object.
        """
        return self._shape_predictor(image, face_rect)

    def encode(
        self, image: np.ndarray, face_rect: dlib.rectangle
    ) -> np.ndarray:
        """Generate a 128-d embedding for a detected face.

        Args:
            image: BGR image as numpy array.
            face_rect: dlib rectangle bounding the face.

        Returns:
            1-D numpy array of shape (128,).
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        landmarks = self.get_landmarks(rgb, face_rect)
        embedding = self._face_rec_model.compute_face_descriptor(rgb, landmarks)
        return np.array(embedding, dtype=np.float64)

    def encode_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        """Encode an already-aligned and cropped face chip (150x150 RGB).

        Args:
            aligned_face: Aligned face image (150, 150, 3) in RGB.

        Returns:
            1-D numpy array of shape (128,).
        """
        # dlib expects the face chip directly
        descriptor = self._face_rec_model.compute_face_descriptor(aligned_face)
        return np.array(descriptor, dtype=np.float64)
