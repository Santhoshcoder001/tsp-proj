# Multi-Stage Facial Biometric Attendance System

A three-checkpoint face recognition attendance and behavioral analytics system built with Python, OpenCV, and dlib.

## How It Works

Attendance is granted **only** when a student passes all three sequential checkpoints:

```
Attendance = C1 (Campus Entry) ∧ C2 (Class Start) ∧ C3 (Class End)
```

| Screen | Checkpoint | Purpose |
|--------|-----------|---------|
| Campus Entry | C1 | Verifies identity at the campus gate |
| Class Start | C2 | Confirms presence when class begins |
| Class End | C3 | Confirms presence at class completion |

## Project Structure

```
app/
├── main.py              # CLI entry point
├── config.py            # All configurable parameters
├── create_admin.py      # Admin user setup script
├── enroll.py            # Face enrollment via camera
├── check_attendance.py  # CLI attendance checker
├── screens/             # 3 checkpoint screen modules
├── core/                # Face detection, encoding, matching, camera
│   └── faiss_matcher.py # FAISS-accelerated face search
├── attendance/          # Validator (C1∧C2∧C3), logger, data models
├── analytics/           # Feature engineering, anomaly detection, reports
│   └── mental_health_scorer.py  # Weekly behavioral risk scoring
├── auth/                # JWT authentication + role-based access control
│   ├── jwt_auth.py      # Token generation and verification
│   └── roles.py         # RBAC permissions (admin, faculty, student)
├── dashboard/           # Streamlit web dashboard
│   └── app.py           # Web UI with login, reports, analytics
└── utils/               # DB helpers, image preprocessing
tests/                   # pytest test suite
Dockerfile               # Docker container build
docker-compose.yml       # One-command deployment
```

## Setup

.venv\Scripts\activate  

```bash
pip install -r requirements.txt
```

You'll also need these pre-trained model files in `models/`:
- `shape_predictor_68_face_landmarks.dat` — [dlib](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
- `dlib_face_recognition_resnet_model_v1.dat` — [dlib](http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2)

## Usage

```bash
# Initialize DB and run a single checkpoint screen
python -m app.main campus-entry
python -m app.main class-start
python -m app.main class-end

# Run all screens sequentially
python -m app.main all

# Override camera index
python -m app.main campus-entry --camera 1
```

Press **q** to quit any screen (only works after the 60-second minimum time per screen).

## Enrolling Faces

Before the system can recognize students, you need to enroll their faces:

```bash
python -m app.enroll --id STU001 --name "John Doe" --department "CS"
```

1. The camera opens with a live preview
2. A **green box** appears when a face is detected
3. Press **SPACE** to capture and enroll the face
4. Press **Q** to cancel

This saves:
- Face image → `data/known_faces/STU001/face_001.jpg`
- 128-d face encoding → database

Enroll as many students as needed:

```bash
python -m app.enroll --id STU002 --name "Jane Smith" --department "ECE"
python -m app.enroll --id STU003 --name "Bob Wilson" --department "ME"
```

To enroll multiple photos for the same student (improves accuracy), run the command again with the same `--id` — it saves additional images (`face_002.jpg`, etc.) and updates the encoding.

## Checking Attendance

After running the checkpoint screens, check who was present:

```bash
# All students for today
python -m app.check_attendance

# All students for a specific date
python -m app.check_attendance --date 2026-03-02

# Detailed log for one student
python -m app.check_attendance --date 2026-03-02 --student STU001
```

Output example:

```
======================================================================
  ATTENDANCE REPORT — 2026-03-02
======================================================================
  Student ID   Name                  C1     C2     C3   Status
  ------------ -------------------- ------ ------ ------ ----------
  STU001       John Doe              YES    YES    YES  PRESENT
  STU002       Jane Smith            YES    YES     -   PARTIAL
  STU003       Bob Wilson             -      -      -   ABSENT
======================================================================
  Total: 3  |  Present: 1  |  Absent/Partial: 2
```

- **PRESENT** — All 3 checkpoints verified (C1 ∧ C2 ∧ C3)
- **PARTIAL** — Some checkpoints missing (e.g., early exit)
- **ABSENT** — No checkpoints recorded

## Running Tests

```bash
pytest tests/ -v
```

## Web Dashboard (Streamlit)

The system includes a full web dashboard with login, reports, and analytics.

### 1. Create an admin account

```bash
python -m app.create_admin
```

### 2. Launch the dashboard

```bash
streamlit run app/dashboard/app.py
```

Open http://localhost:8501 in your browser. Log in with the admin credentials.

### Dashboard Pages

| Page | Role Required | Description |
|------|--------------|-------------|
| Dashboard | All | Overview metrics, today's check-ins |
| Attendance Reports | Faculty+ | Daily reports, CSV export |
| My Attendance | Student+ | Student's own checkpoint history |
| Analytics | Faculty+ | Behavioral features, anomaly detection |
| Enrollment | Admin | View enrolled students |
| User Management | Admin | Create users, assign roles |

### Roles

| Role | Permissions |
|------|------------|
| **Admin** | Full access — manage users, enroll students, configure system |
| **Faculty** | View attendance reports, run analytics, manage classes |
| **Student** | View own attendance only |

## Mental Health Scoring

The system computes a **weekly behavioral score (0–100)** per student using six metrics derived from checkpoint data:

| Metric | Weight | Description |
|--------|--------|-------------|
| Attendance ratio | 30% | Full-attendance days (C1∧C2∧C3) / 7 |
| Absence streak | 20% | Longest consecutive absent days in the week |
| Early exit frequency | 15% | Days with C1+C2 but no C3 / attended days |
| Campus-only ratio | 15% | Days with only C1 / attended days |
| Variance | 10% | Day-to-day presence variance |
| Trend slope | 10% | Linear trend across the 7 days |

All metrics are normalized to 0–1 (1 = healthiest), weighted-summed, and scaled to 0–100. If the anomaly detector flags a student, **10 points are deducted**.

### Risk Categories

| Category | Score Range | Meaning |
|----------|------------|----------|
| **Stable** | 75–100 | Consistent attendance, no concerns |
| **Mild** | 50–74 | Minor irregularities |
| **Moderate** | 25–49 | Notable pattern changes, warrants attention |
| **High** | 0–24 | Significant disengagement, intervention recommended |

### Usage

```python
from app.analytics.mental_health_scorer import MentalHealthScorer
from app import config

scorer = MentalHealthScorer(str(config.DB_PATH))
results = scorer.score_week("2026-02-23", anomaly_flags={"STU001"})
print(results[["student_id", "adjusted_score", "risk_category"]])
```

## FAISS Fast Matching

For large galleries (100+ students), the system includes a FAISS-based matcher (`app/core/faiss_matcher.py`) that uses optimized vector search instead of brute-force comparison. To use it in screens, replace `FaceMatcher` with `FAISSMatcher`:

```python
from app.core.faiss_matcher import FAISSMatcher
matcher = FAISSMatcher()
matcher.load_gallery(known_encodings)
```

## Docker Deployment

### Build and run with Docker Compose

```bash
docker-compose up --build -d
```

The dashboard will be available at http://localhost:8501.

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `JWT_SECRET` | auto-generated | Secret key for JWT token signing |
| `LOG_LEVEL` | INFO | Logging verbosity |

## Configuration

All parameters are in [`app/config.py`](app/config.py):
- Camera IDs, detection method (HOG/CNN)
- Match threshold, distance metric
- Checkpoint timeouts
- Anomaly detection sensitivity
