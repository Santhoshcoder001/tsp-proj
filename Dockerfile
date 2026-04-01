FROM python:3.13-slim

WORKDIR /app

# System dependencies for dlib and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libopencv-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Download dlib models if not present
RUN python -c "\
import os, urllib.request, bz2, shutil; \
os.makedirs('models', exist_ok=True); \
models = [ \
    ('shape_predictor_68_face_landmarks.dat', 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2'), \
    ('dlib_face_recognition_resnet_model_v1.dat', 'http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2'), \
]; \
[( \
    urllib.request.urlretrieve(url, f'models/{name}.bz2'), \
    shutil.copyfileobj(bz2.BZ2File(f'models/{name}.bz2'), open(f'models/{name}', 'wb')), \
    os.remove(f'models/{name}.bz2') \
) for name, url in models if not os.path.exists(f'models/{name}')]"

# Initialize database
RUN python -c "from app.utils.db import init_db; from app import config; init_db(str(config.DB_PATH))"

EXPOSE 8501

# Default: run Streamlit dashboard
CMD ["streamlit", "run", "app/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
