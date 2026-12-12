# syntax=docker/dockerfile:1
# DepthWizard: API + 3D viewer, CPU inference. Build: docker build -t depthwizard .
# Run:   docker run -p 8000:8000 -v dw-data:/data -v dw-models:/models depthwizard
# Model: the default checkpoint (v3a-base) is downloaded once into /models and verified by SHA-256.
#        Offline: mount a checkpoint and set DEPTHWIZARD_WEIGHTS=/models/v3a_base.pt

FROM node:22-alpine AS viewer
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build            # writes ../depthwizard/static

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEPTHWIZARD_DATA=/data DEPTHWIZARD_CACHE=/models DEPTHWIZARD_HOST=0.0.0.0 DEPTHWIZARD_PORT=8000
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
WORKDIR /app
COPY pyproject.toml README.md ./
COPY depthwizard/ depthwizard/
COPY --from=viewer /src/depthwizard/static/ depthwizard/static/
RUN pip install . && useradd --create-home --uid 10001 app && mkdir -p /data /models && chown app /data /models
USER app
VOLUME ["/data", "/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"
CMD ["depthwizard", "serve", "--no-browser"]
