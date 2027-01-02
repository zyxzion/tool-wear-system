FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_VISIBLE_DEVICES=""

WORKDIR /app

# 先安装 CPU 版 PyTorch，避免镜像拉取数 GB CUDA 依赖
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install fastapi "uvicorn[standard]" sqlalchemy pydantic pillow python-multipart \
       numpy pandas scikit-learn scikit-image pymysql httpx

COPY backend ./backend
COPY frontend ./frontend
COPY model/weights ./model/weights

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/uploads \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json', timeout=3)" || exit 1

CMD ["sh", "-c", "cd /app/backend && python seed.py && exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"]
