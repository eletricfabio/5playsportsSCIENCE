FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# Dependências do sistema para OpenCV headless, FFmpeg (H.264) e PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instala PyTorch/Torchvision otimizados para CPU antes do Ultralytics para evitar pacotes CUDA
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Cria diretórios de dados e modelos com permissão aberta para execução no Hugging Face Spaces
RUN mkdir -p /app/data/uploads /app/data/outputs /app/models \
    && chmod -R 777 /app/data /app/models

# Pré-baixa o peso yolo11n.pt durante o build para inicialização instantânea em produção
RUN python -c "from ultralytics import YOLO; import shutil, pathlib; m = YOLO('yolo11n.pt'); src = pathlib.Path('yolo11n.pt'); dst = pathlib.Path('/app/models/yolo11n.pt'); shutil.move(str(src), str(dst)) if src.exists() else None" \
    && chmod -R 777 /app/models

COPY app ./app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
