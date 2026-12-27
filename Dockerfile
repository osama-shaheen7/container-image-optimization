# syntax=docker/dockerfile:1.7
# Optimized inference image.
#   * CPU wheel index: a CPU service has no use for the CUDA wheels pip would pull
#   * multi-stage: the venv is built in one stage and only the venv is copied
#   * pinned direct dependencies, pinned base digest, pinned model revision
#   * non-root, healthcheck, and two targets so the same code can be measured with
#     the weights baked in (default), or left out for a mount / startup fetch
#
# Build the self-contained image:      docker build -t distilbert-sst2:opt .
# Build it without weights:            docker build --target noload -t distilbert-sst2:opt-noload .
ARG PYTHON_IMAGE=python:3.11-slim@sha256:0601b079dbe4641570f9a6f8094aa12f927dca72f81bf7419fb32fd40184dbcb

FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# torch first: it is the slowest and least volatile layer, so it is kept out of the
# way of everything that changes more often. The +cpu local version exists only on
# the PyTorch index, so PyPI cannot shadow it; its dependencies come from PyPI.
# The cache mount holds downloaded wheels between builds and never reaches a layer.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --index-url https://pypi.org/simple \
                --extra-index-url https://download.pytorch.org/whl/cpu \
                torch==2.16.0+cpu
# Dependency manifest before application code: a code edit does not reinstall these.
COPY app/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install -r /tmp/requirements.txt

FROM ${PYTHON_IMAGE} AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    MODEL_DIR=/models \
    HF_HOME=/tmp/hf
WORKDIR /app
# Same base and same path as the builder, so the copied venv's absolute paths and
# its glibc/libstdc++ expectations are exactly the ones it was built against.
COPY --from=builder /opt/venv /opt/venv
# The user and the model directory exist before any application file is copied, so
# a code edit rebuilds only the last layer.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser \
 && mkdir -p /models /tmp/hf \
 && chown 10001:10001 /models /tmp/hf
COPY --chown=10001:10001 app/app.py app/entrypoint.sh /app/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=180s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"
ENTRYPOINT ["/bin/sh", "/app/entrypoint.sh"]

# No weights in the image: for a mounted volume, or a download at startup into
# HF_HOME (writable, owned by the runtime user).
FROM runtime AS noload

# Default target, and deliberately last so a plain `docker build .` produces the
# self-contained image rather than an image that cannot serve without a mount.
FROM runtime AS baked
COPY --chown=10001:10001 weights/ /models/
