FROM python:3.13-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2 \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_ANALYTICS_ENABLED=False
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-tahap2.txt requirements-uas-tahap6.txt requirements-railway.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements-railway.txt && python -m pip check
COPY app.py ./
COPY src/ src/
COPY ui/ ui/
COPY scripts/13_verify_app.py scripts/13_verify_app.py
COPY tests/ tests/
COPY tools/ tools/
COPY payload/ payload/
COPY deploy/ deploy/
RUN python deploy/fetch_models.py && python scripts/13_verify_app.py --check \
    && python tools/r03_verify_local.py --project . \
    && python -m unittest discover -s tests -p 'test_r03_*.py' -v \
    && python deploy/verify_parity.py
CMD ["sh", "-c", "export GRADIO_SERVER_PORT=\"${PORT:-7860}\"; exec python app.py"]
