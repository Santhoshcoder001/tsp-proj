# Workflow Methods Used

This document summarizes the methods used in this project, grouped by technologies, models, techniques, and algorithms.

## Technologies Used

### Programming and Runtime
- Python 3.x

### Computer Vision and Biometrics
- OpenCV (`opencv-python`) for camera access and image operations
- dlib (`dlib` / `dlib-bin`) for face detection, landmarks, and embeddings

### Data and Machine Learning
- NumPy for numerical and vector operations
- pandas for tabular attendance analytics
- scikit-learn for preprocessing and anomaly detection
- FAISS (`faiss-cpu`) for fast vector similarity search

### Application and Security
- Streamlit for the web dashboard UI
- PyJWT for JWT-based authentication

### Storage, Testing, and Deployment
- SQLite (via Python standard library) for attendance and user data persistence
- pytest for automated unit testing
- Docker and Docker Compose for containerized deployment

## Techniques Used

### Biometric Recognition Techniques
- HOG/CNN-based face detection
- Landmark-guided face alignment support (68-point landmarks)
- 128-dimensional face embedding generation
- Threshold-based identity verification

### Matching and Retrieval Techniques
- Nearest-neighbor face matching with configurable distance metrics (`l2` / `cosine`)
- FAISS `IndexFlatL2`-based high-speed embedding lookup
- Top-k candidate retrieval for ranking potential matches

### Attendance Validation Techniques
- Multi-stage checkpoint validation (`C1 -> C2 -> C3`)
- Rule-based temporal consistency checks between checkpoints
- Batch validation for daily attendance status generation

### Behavioral Analytics Techniques
- Per-student feature engineering from checkpoint event logs
- Feature normalization using `StandardScaler`
- Ensemble anomaly detection using `IsolationForest` and `LocalOutlierFactor`
- Weighted weekly behavioral scoring with anomaly-aware penalty

### Security and Access Control Techniques
- JWT-based stateless authentication
- Role-based access control (admin/faculty/student)

### Engineering and Delivery Techniques
- Modular package-oriented project architecture
- Containerized runtime for reproducible deployment
- Test-driven verification using focused unit tests

## Models

### Biometric Models
- `dlib.get_frontal_face_detector()` (HOG-based face detector)
- `dlib.cnn_face_detection_model_v1()` (CNN face detector, optional)
- `dlib.shape_predictor()` with `shape_predictor_68_face_landmarks.dat` (68-point face landmarks)
- `dlib.face_recognition_model_v1()` with `dlib_face_recognition_resnet_model_v1.dat` (128-d face embedding model)

### Analytics Models
- `IsolationForest` (scikit-learn) for anomaly detection
- `LocalOutlierFactor` (scikit-learn) for anomaly detection
- `StandardScaler` (scikit-learn) for feature normalization before anomaly detection

## Frameworks and Libraries

### Core Stack
- Python
- OpenCV (`opencv-python`) for camera/image processing
- dlib (`dlib`/`dlib-bin`) for detection, landmarks, and embeddings
- NumPy for vector math
- pandas for tabular analytics and reporting

### Machine Learning and Search
- scikit-learn for anomaly detection and preprocessing
- FAISS (`faiss-cpu`) for fast nearest-neighbor embedding search

### Application and Security
- Streamlit for the web dashboard UI
- PyJWT for token-based authentication (JWT)

### Testing and Deployment
- pytest for test suite
- Docker and Docker Compose for containerized deployment

## Algorithms and Methods

### Face Recognition Pipeline
1. Capture frame from camera.
2. Detect face using HOG or CNN detector.
3. Extract 68 landmarks for alignment support.
4. Encode face into a 128-dimensional embedding.
5. Match embedding using:
   - Brute-force nearest neighbor with configurable metric (`l2` or `cosine`), or
   - FAISS `IndexFlatL2` for faster large-gallery search.
6. Accept match if distance is within `MATCH_THRESHOLD`.

### Attendance Validation Logic
- Three-checkpoint rule:
  - `Attendance = C1 (Campus Entry) AND C2 (Class Start) AND C3 (Class End)`
- Temporal constraints:
  - `C2 - C1 <= CAMPUS_TO_CLASS_TIMEOUT`
  - `C3 - C2 <= CLASS_SESSION_MAX_DURATION`
- If checkpoints exist but time constraints fail, status becomes partial.

### Feature Engineering Methods
- Per-student aggregation from checkpoint events.
- Features include:
  - attendance rate
  - partial attendance count
  - average confidence
  - C1->C2 and C2->C3 timing gaps
  - late arrivals and early exits
  - maximum full-attendance streak
  - dominant attendance weekday

### Anomaly Detection Strategy
- Build feature matrix from attendance history.
- Apply `StandardScaler`.
- Run both:
  - `IsolationForest`
  - `LocalOutlierFactor`
- Mark student as anomaly if either model flags it.

### Mental Health Scoring Method
- Weekly score computed from weighted behavioral metrics:
  - attendance ratio
  - absence streak
  - early exit frequency
  - campus-only ratio
  - variance of daily presence
  - trend slope
- Normalize each metric to 0-1 (1 = healthier), take weighted sum, scale to 0-100.
- Apply anomaly penalty when flagged.
- Classify into `Stable`, `Mild`, `Moderate`, or `High` risk.

### Confusion Matrix and Classification Metrics
- Evaluation labels are multi-class attendance statuses:
  - `present`
  - `partial`
  - `absent`
- Build a 3x3 confusion matrix where:
  - rows = actual labels (`y_true`)
  - columns = predicted labels (`y_pred`)
- Overall and class-wise metrics reported:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Macro and weighted averages

Formulas:

```text
Accuracy = (sum of diagonal elements of confusion matrix) / N

Precision(class_i) = TP_i / (TP_i + FP_i)
Recall(class_i)    = TP_i / (TP_i + FN_i)
F1(class_i)        = 2 * Precision_i * Recall_i / (Precision_i + Recall_i)

Macro average    = unweighted mean of per-class metric values
Weighted average = support-weighted mean of per-class metric values
```

Implementation in this project:

```python
from app.analytics.reporter import Reporter
import pandas as pd

reporter = Reporter("path/to/attendance.db")

# Ground truth must include: student_id, actual_status
truth = pd.DataFrame(
    {
        "student_id": ["STU001", "STU002", "STU003"],
        "actual_status": ["present", "partial", "absent"],
    }
)

metrics = reporter.confusion_matrix_report("2026-03-02", truth)
print(metrics["overall_metrics"])      # accuracy, precision, recall, f1
print(metrics["confusion_matrix"])     # 3x3 matrix
print(metrics["per_class_metrics"])    # class-wise precision/recall/f1/support
```
