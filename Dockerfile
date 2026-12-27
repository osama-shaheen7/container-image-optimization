# syntax=docker/dockerfile:1.7
# Optimized inference image.
#   * devel-free: nothing here compiles CUDA, so no nvcc/headers ever enter the image
#   * multi-stage: the build toolchain and pip cache never reach the final layers
#   * CPU wheel index: no nvidia-* CUDA wheels in a CPU deployment
#   * weights: only model.safetensors + tokenizer, at a pinned revision
# Build:  docker build --target baked -t distilbert-sst2:opt .
#         docker build --target noload -t distilbert-sst2:opt-noload .
ARG PYTHON_IMAGE=python:3.11-slim@sha256:0601b079dbe4641570f9a6f8094aa12f927dca72f81bf7419fb32fd40184dbcb

FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Dependency manifest first: a code edit does not invalidate this layer.
COPY app/requirements.txt /tmp/requirements.txt
# torch comes from the CPU-only wheel index (+cpu only exists there, so the exact
# pin cannot be satisfied by a same-named package on PyPI); its dependencies come
# from PyPI. The cache mount keeps downloaded wheels between builds and is never
# committed into the image.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --index-url https://pypi.org/simple \
                --extra-index-url https://download.pytorch.org/whl/cpu \
                torch==2.16.0+cpu \
 && pip install -r /tmp/requirements.txt

FROM ${PYTHON_IMAGE} AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    MODEL_DIR=/models
WORKDIR /app
# Same base and same path as the builder, so the copied venv's absolute paths and
# its glibc/libstdc++ expectations are exactly the ones it was built against.
COPY --from=builder /opt/venv /opt/venv
COPY app/app.py app/entrypoint.sh /app/
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser \
 && chown -R 10001:10001 /app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=180s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"
ENTRYPOINT ["/bin/sh", "/app/entrypoint.sh"]

# Weights baked in: the image is self-contained, larger, and every weight change
# means a new image layer.
FROM runtime AS baked
COPY --chown=10001:10001 weights/ /models/

# No weights in the image: for a mounted volume, or a download at startup.
FROM runtime AS noload
