"""Image preprocessing utilities for face recognition pipeline."""

from typing import Tuple

import cv2
import dlib
import numpy as np


def resize_image(
    image: np.ndarray, width: int = 640
) -> np.ndarray:
    """Resize an image maintaining aspect ratio.

    Args:
        image: Input image (H, W, C).
        width: Target width in pixels.

    Returns:
        Resized image.
    """
    h, w = image.shape[:2]
    ratio = width / w
    new_h = int(h * ratio)
    return cv2.resize(image, (width, new_h), interpolation=cv2.INTER_AREA)


def align_face(
    image: np.ndarray,
    landmarks: dlib.full_object_detection,
    desired_size: Tuple[int, int] = (150, 150),
) -> np.ndarray:
    """Align a face using eye landmarks.

    Computes an affine transform based on the positions of the left and
    right eye centers, then warps the face to a canonical orientation.

    Args:
        image: Input BGR image.
        landmarks: 68-point facial landmarks from dlib.
        desired_size: Output face chip dimensions (W, H).

    Returns:
        Aligned face image of shape (desired_size[1], desired_size[0], 3).
    """
    # Left eye: landmarks 36-41, Right eye: landmarks 42-47
    left_eye_pts = np.array(
        [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)],
        dtype=np.float32,
    )
    right_eye_pts = np.array(
        [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)],
        dtype=np.float32,
    )

    left_center = left_eye_pts.mean(axis=0)
    right_center = right_eye_pts.mean(axis=0)

    # Compute angle between eye centers
    dy = right_center[1] - left_center[1]
    dx = right_center[0] - left_center[0]
    angle = np.degrees(np.arctan2(dy, dx))

    # Center between the eyes
    eyes_center = (
        (left_center[0] + right_center[0]) / 2.0,
        (left_center[1] + right_center[1]) / 2.0,
    )

    # Rotation matrix
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale=1.0)
    aligned = cv2.warpAffine(
        image, M, (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC,
    )

    # Crop to desired size around the face center
    cx, cy = int(eyes_center[0]), int(eyes_center[1])
    hw, hh = desired_size[0] // 2, desired_size[1] // 2
    face_chip = aligned[
        max(0, cy - hh): cy + hh,
        max(0, cx - hw): cx + hw,
    ]

    return cv2.resize(face_chip, desired_size, interpolation=cv2.INTER_AREA)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize pixel values to [0, 1] float range.

    Args:
        image: Input image with uint8 values (0–255).

    Returns:
        Float32 image with values in [0, 1].
    """
    return image.astype(np.float32) / 255.0


def draw_detection(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw a bounding box and label on an image.

    Args:
        image: Input BGR image (modified in-place).
        bbox: (x, y, w, h) bounding box.
        label: Text label to display above the box.
        color: BGR color tuple.

    Returns:
        Image with annotations drawn.
    """
    x, y, w, h = bbox
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        image, label, (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
    )
    return image
