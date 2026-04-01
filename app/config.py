"""Global configuration for the facial biometric attendance system."""

import os
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWN_FACES_DIR = DATA_DIR / "known_faces"
LOGS_DIR = DATA_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

# ─── Database ────────────────────────────────────────────────────────────────
DB_PATH = DATA_DIR / "attendance.db"

# ─── Camera IDs ──────────────────────────────────────────────────────────────
CAMERA_CAMPUS_ENTRY = 0   # Camera index for campus gate
CAMERA_CLASS_START = 0    # Camera index for class-start checkpoint
CAMERA_CLASS_END = 0      # Camera index for class-end checkpoint

# ─── Face Detection ──────────────────────────────────────────────────────────
# "hog" (faster, CPU) or "cnn" (more accurate, GPU recommended)
DETECTION_METHOD = "hog"
# dlib 68-landmark shape predictor model path
SHAPE_PREDICTOR_PATH = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"

# ─── Face Encoding (FaceNet) ────────────────────────────────────────────────
EMBEDDING_DIM = 128
# Path to FaceNet weights (keras or pytorch)
FACENET_MODEL_PATH = MODELS_DIR / "facenet_keras.h5"

# ─── Face Matching ───────────────────────────────────────────────────────────
# Maximum L2 distance to consider a match (lower = stricter)
MATCH_THRESHOLD = 0.6
# Similarity metric: "l2" or "cosine"
MATCH_METRIC = "l2"

# ─── Checkpoint Timeouts (seconds) ──────────────────────────────────────────
# Maximum gap between campus entry and class start
CAMPUS_TO_CLASS_TIMEOUT = 1800   # 30 minutes
# Maximum allowed duration for a class session
CLASS_SESSION_MAX_DURATION = 7200  # 2 hours

# ─── Analytics ───────────────────────────────────────────────────────────────
# Isolation Forest contamination parameter
ANOMALY_CONTAMINATION = 0.05
# Minimum attendance records required before running anomaly detection
MIN_RECORDS_FOR_ANALYSIS = 30

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
