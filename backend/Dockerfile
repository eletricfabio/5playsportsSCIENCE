# Stage 1: Exporta YOLO11n para ONNX no build (evita carregar PyTorch em runtime)
FROM python:3.11-slim AS model-exporter

ARG YOLO_EXPORT_IMGSZ=480

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    YOLO_VERBOSE=False

WORKDIR /export

# Bibliotecas mínimas exigidas pelo cv2 (puxado transitivamente pelo ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libxcb1 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir "ultralytics>=8.3.0,<9.0.0" "onnx>=1.16.0,<2.0.0"

RUN python -c "from ultralytics import YOLO; import shutil, pathlib; m = YOLO('yolo11n.pt'); exported = pathlib.Path(m.export(format='onnx', imgsz=${YOLO_EXPORT_IMGSZ}, dynamic=False, simplify=False)); shutil.move(str(exported), '/export/yolo11n.onnx')"

# Stage 2: Runtime ultraleve (sem PyTorch, sem Torchvision, sem Ultralytics)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    OPENCV_LOG_LEVEL=ERROR \
    YOLO_VERBOSE=False \
    ULTRALYTICS_SETTINGS=False \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    YOLO_BACKEND=onnx \
    ONNX_MODEL_PATH=/app/models/yolo11n.onnx

# Dependências do sistema para OpenCV headless, FFmpeg (H.264) e ONNX Runtime CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-runtime.txt .
# Remove opencv-python puxado transitivamente pelo supervision e garante apenas a versão headless
RUN pip install --no-cache-dir -r requirements-runtime.txt \
    && (pip uninstall -y opencv-python || true) \
    && pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.10.0,<5.0.0"

RUN mkdir -p /app/data/uploads /app/data/outputs /app/models \
    && chmod -R 777 /app/data /app/models

COPY --from=model-exporter /export/yolo11n.onnx /app/models/yolo11n.onnx
RUN chmod 644 /app/models/yolo11n.onnx

COPY app ./app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
