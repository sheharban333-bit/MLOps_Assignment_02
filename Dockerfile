# ==================================
# Stage 1: Model Training
# ==================================
FROM python:3.10.19-slim AS trainer

ARG MODEL_VERSION=1.0.0

WORKDIR /app

# Install training dependencies
COPY requirements.txt .
COPY wheelhouse/ /tmp/wheelhouse/
RUN pip install --no-index --find-links=/tmp/wheelhouse --no-cache-dir -r requirements.txt \
    && rm -rf /tmp/wheelhouse
# Copy dataset and training files
COPY data/raw/breast_cancer.csv data/raw/breast_cancer.csv
COPY training/ training/
COPY params.yaml .

# Train model
RUN python training/train.py \
    --data-path data/raw/breast_cancer.csv \
    --output-dir models \
    --model-version ${MODEL_VERSION}


# ==================================
# Stage 2: Production API
# ==================================
FROM python:3.10.19-slim AS production

ARG MODEL_VERSION=1.0.0
ARG GIT_SHA=unknown

WORKDIR /app

# Runtime configuration
ENV MODEL_PATH=/app/models/model.joblib
ENV DECISION_THRESHOLD=0.5
ENV LOG_LEVEL=INFO
ENV MODEL_VERSION=${MODEL_VERSION}
ENV GIT_SHA=${GIT_SHA}
ENV PYTHONUNBUFFERED=1

# Install serving dependencies only
COPY wheelhouse/ /tmp/wheelhouse/
RUN pip install --no-index --find-links=/tmp/wheelhouse --no-cache-dir \
    fastapi==0.162.0 \
    uvicorn==0.54.0 \
    pandas==2.3.3 \
    scikit-learn==1.7.2 \
    numpy==2.2.6 \
    scipy==1.15.3 \
    joblib==1.6.0 \
    redis==6.4.0 \
    && rm -rf /tmp/wheelhouse
# Copy application code
COPY app/ app/

# Copy trained model from training stage
COPY --from=trainer /app/models/ models/

# Image labels
LABEL org.opencontainers.image.version=${MODEL_VERSION}
LABEL org.opencontainers.image.revision=${GIT_SHA}

# Non-root user
RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# API startup
ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["app.main:app", "--host", "0.0.0.0", "--port", "8000"]