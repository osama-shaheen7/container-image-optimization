# Container image optimization for a small transformer inference service

Companion repository for the report `report.md`. It contains the two Dockerfiles being
compared, the third GPU reference image, the service they run, and the harness that
produces every number in the report.

## What is here

| Path | What it is |
| --- | --- |
| `report.md` | The report: CUDA base images, layer caching, multi-stage builds, weight handling, measurements |
| `Dockerfile.naive` | Baseline image, the pattern most projects start from |
| `Dockerfile` | Optimized image, multi-stage, with `baked` and `noload` targets |
| `Dockerfile.naive-gpu` | Realistic GPU starting point (`pytorch/pytorch` CUDA runtime), size only |
| `app/app.py` | FastAPI service, `POST /predict`, distilbert SST-2, CPU inference, startup timings |
| `app/requirements.txt` | Direct dependencies, pinned to exact versions (input to the lock) |
| `app/requirements.lock.txt` | Every dependency, transitive ones included, with a sha256 for every artifact |
| `Dockerfile.lock` | Resolves and hashes the full dependency set on the same base image |
| `scripts/fetch_weights.py` | Downloads only the files the service needs at a pinned revision and verifies the weight hash |
| `scripts/measure.py` | Builds one variant and measures size, build time and cold start |
| `.github/workflows/build-and-measure.yml` | Runs all five variants on GitHub Actions and commits `results/*.json` |

## Reproduce

```bash
# regenerate the lock (only needed if the direct dependencies change)
docker build -f Dockerfile.lock -t glynac/lock . && mkdir -p out && docker run --rm -v "$PWD/out:/out" glynac/lock

python -m venv .venv && . .venv/bin/activate
pip install "huggingface_hub==2.8.0"
python scripts/fetch_weights.py --out weights

# baseline
python scripts/measure.py --variant naive

# optimized, weights baked in
python scripts/measure.py --variant opt-baked

# optimized, weights mounted at run time
python scripts/measure.py --variant opt-mount

# optimized, weights downloaded at startup
python scripts/measure.py --variant opt-lazy

# GPU reference, size only (no GPU on the measuring host)
python scripts/measure.py --variant naive-gpu
```

Each run writes `results/<variant>.json` with the raw measurements. Nothing in the report
is estimated: a number that could not be measured is `null` and the reason is in `notes`.

## Pinned inputs

- `python:3.11-slim@sha256:0601b079dbe4641570f9a6f8094aa12f927dca72f81bf7419fb32fd40184dbcb`
- `torch==2.16.0+cpu` from `https://download.pytorch.org/whl/cpu`, and every other dependency, locked with hashes in `app/requirements.lock.txt` and installed with `--require-hashes`
- `transformers==5.27.1`, `fastapi==0.168.5`, `uvicorn==0.58.0`
- model `distilbert/distilbert-base-uncased-finetuned-sst-2-english` at revision
  `714eb0fa89d2f80546fda750413ed43d93601a13`, `model.safetensors`
  sha256 `7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa`
