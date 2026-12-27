# Container image optimization for AI workloads

A small transformer inference service, shipped two ways: the image most projects end up with, and an optimized image built on the same application code. Image size, build time and cold start are measured on a real Docker daemon, and every number in this report comes from a command that was actually run. Where a number could not be measured it is marked **not measured** and the reason is given.

Task: Glynac AI DevOps internship, "Container image optimization for AI workloads".

---

## 1. Summary

- The CUDA base image is the largest single decision. Measured from the registry, `nvidia/cuda:12.4.1-devel-ubuntu22.04` is **4,112 MB** compressed against **1,466 MB** for `-runtime`. The devel-only toolchain layer is **2,646 MB**, and an inference container never runs `nvcc`.
- A plain `pip install torch` on Linux is not a CPU install. The 2.16.0 Linux wheel (547 MB) declares six `nvidia-*` CUDA wheels plus `triton` as dependencies, so a naive image pulls several GB of CUDA libraries into a service that will only ever run on CPU.
- Multi-stage builds are what make the toolchain removable. The build stage keeps the compiler and the pip cache; the final stage gets a virtualenv and the application.
- Model weights are the second size problem. The distilbert SST-2 repository is **1,340 MB** across five framework copies (`model.safetensors`, `pytorch_model.bin`, `tf_model.h5`, `rust_model.ot`, `onnx/`). The service needs **about 269 MB** of that. Baking the whole snapshot adds about 1 GB the image can never use.
- Before/after, measured on a 4 vCPU CPU-only runner: the naive image is **6796.3 MiB** and cold-starts in **4.82 s** (median of 10 runs); the optimized image is **627.1 MiB** and cold-starts in **4.26 s**. That is a 91% smaller image and a 12% shorter cold start, with the same application code.

---

## 2. Method

**Application.** One FastAPI service, `POST /predict` with a short text and a distilbert SST-2 sentiment classification, CPU inference. The same `app/` code runs in every image, so differences between images come from the image, not the application.

**Images compared.**

| Variant | Base | What it represents |
| --- | --- | --- |
| `naive` | `python:3.11` (full) | The pattern most projects start from: unpinned `pip install torch transformers`, single stage, root, no cleanup |
| `naive-gpu` | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | The realistic "use the vendor image" starting point for a GPU service. Built and measured for size only |
| `opt-baked` | `python:3.11-slim` pinned by digest | Optimized: multi-stage, CPU wheel index, pinned versions, safetensors only, non-root |
| `opt-mount` | same as `opt-baked` | Weights on a mounted volume instead of in the image |
| `opt-lazy` | same as `opt-baked` | Weights downloaded from the Hub at startup, pinned revision |

**Measurements taken.** Image size (`docker image inspect`), layer breakdown (`docker history`), build time with an empty cache (`docker build --no-cache`), and cold start defined as wall time from `docker run` to the first HTTP 200 from `POST /predict` with a real inference result. Ten trials per runnable image, median reported with min and max. Warm latency is the median of five further predictions in the same container. The service prints its own timing marks (interpreter start, imports done, model loaded, first inference done) so the cold start can be split into stages instead of guessed.

**Fairness rules applied.** Same dependency versions in both CPU images where the point of the comparison is not the version. Same model revision and the same weight files. Same thread limits (`OMP_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), same container limits (`--cpus 2 --memory 4g`), same request payload. Download time is never counted as inference time.

**Host.** GitHub Actions `ubuntu-latest`, no GPU. Docker version and CPU model are recorded in each `results/*.json`.

---

## 3. CUDA base images: base, runtime, devel

NVIDIA publishes the CUDA images in three flavours, and the tags carry the flavour: `<cuda>-<flavour>-<distro>`, with an optional add-on such as `cudnn`.

- **base** carries the CUDA runtime (`libcudart`) and the forward-compatibility package, nothing else. It is for cases where another mechanism supplies the libraries.
- **runtime** adds the CUDA math and communication libraries (`libcublas`, `libcusparse`, `libnpp`, `libnccl`, `cuda-nvtx`). This is the flavour an inference service needs.
- **devel** adds the toolchain: `nvcc`, the CUDA headers and static libraries, `cuda-gdb` and the Nsight tools. It is needed to compile CUDA code, and it is the flavour people leave in the final image by accident.

Measured sizes, compressed, `linux/amd64`, read from the registry manifests on 2026-12-27:

| Image | Compressed | Relative to its runtime variant |
| --- | ---: | ---: |
| `ubuntu:22.04` | 29.9 MB | |
| `python:3.11-slim` | 45.7 MB | |
| `python:3.11` | 410.9 MB | 9.0x slim |
| `nvidia/cuda:12.4.1-base-ubuntu22.04` | 91.8 MB | |
| `nvidia/cuda:12.4.1-runtime-ubuntu22.04` | 1,466.1 MB | 1.0x |
| `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` | 2,136.2 MB | 1.46x |
| `nvidia/cuda:12.4.1-devel-ubuntu22.04` | 4,112.4 MB | 2.80x |
| `nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04` | 4,782.6 MB | 2.24x |
| `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | 3,337.9 MB | |

The layer breakdown says the same thing more directly. In the devel image the single largest layer is **2,646 MB** and it is the one that does not exist in the runtime image; cuDNN adds **670 MB** on top of runtime. So a GPU inference image built on devel carries about 2.6 GB of compilers, headers and static libraries that the running container never touches.

The rule that follows: build on devel or on a full Python image if something needs compiling, run on runtime or slim. Multi-stage builds are the mechanism for that separation, and they are covered in section 5.

Pinning: for a reproducible build, reference the digest rather than the tag. The digests used here are recorded in `results/base_images.json` and in the Dockerfile.

---

## 4. Layer caching

Three separate facts, each with a measurable effect on build time.

**1. Layer order decides what gets rebuilt.** Each instruction is a layer, and a changed layer invalidates every layer after it. Putting the dependency manifest before the application code means a code edit rebuilds only the small copy layer, not the multi-minute dependency install. The optimized Dockerfile does exactly that: `COPY app/requirements.txt` then the install, and only afterwards `COPY app/app.py`.

**2. `apt-get update` and `apt-get install` belong in one `RUN`, with the lists removed in the same layer.** If the update is its own layer, a later install can use a stale index. If the package lists are removed in a later layer, they stay in the earlier layer anyway, because layers are additive: deleting a file in a new layer does not shrink the old one. One `RUN`, ending in `rm -rf /var/lib/apt/lists/*`.

**3. BuildKit cache mounts speed up rebuilds without bloating the image.** `RUN --mount=type=cache,target=/root/.cache/pip` keeps the downloaded wheels outside the layer being committed, so the cache survives between builds and does not ship. The optimized Dockerfile uses it with `sharing=locked` so parallel builds do not corrupt the same cache.

Build time with an empty cache for the optimized image: **109.5 s** (section 7).

---

## 5. Multi-stage builds

The pattern: a `builder` stage installs dependencies into a virtualenv at `/opt/venv`; the final stage starts from the same base image and copies only `/opt/venv` and the application. Compilers, headers, the pip cache and the whole toolchain stay behind in the builder.

Four pitfalls decide whether this actually works, and the Dockerfile is written around them:

1. **Absolute paths in a virtualenv.** A venv records its own prefix. Copy it to a different path and entry points break. The optimized image keeps the same path (`/opt/venv`) in both stages.
2. **Same base, same ABI.** Copying a venv built on one distribution into a runtime based on another risks a `glibc` or `libstdc++` mismatch that only appears at import time. Both stages here use the same pinned `python:3.11-slim` digest, which also matches the manylinux tag of the wheels.
3. **The right wheels.** `pip install torch` on Linux resolves the CUDA build. For a CPU service that is several GB of unused libraries, so the optimized image installs from `https://download.pytorch.org/whl/cpu` and pins `torch==2.16.0+cpu`. For a GPU service the opposite applies: the wheel has to match the CUDA runtime in the base image, which is why the CUDA version and the wheel version are pinned together.
4. **Multi-stage alone does not shrink anything.** If both stages carry the same dependencies, the final image is the same size with more complexity. The saving comes from what is *not* copied.

---

## 6. Model weight handling

Three ways to get weights into a running container, with different costs:

| | Image size | Cold start | Reproducibility | Air-gapped |
| --- | --- | --- | --- | --- |
| Baked into the image | + the weight files, once per weight change | No network at start; the weights are in the local layer cache | High: the image digest covers the weights | Works |
| Mounted volume | Weights are not in the image at all | Depends on the storage behind the mount | High if the volume is versioned | Works |
| Downloaded at startup | Smallest image | Adds a network download to every cold start | Only if the revision is pinned | Fails without a mirror |

Two measured facts shape this section:

- The distilbert SST-2 repository is **1,340 MB** in total: `model.safetensors` 267.8 MB, `pytorch_model.bin` 267.8 MB, `tf_model.h5` 268.0 MB, `rust_model.ot` 267.9 MB, `onnx/model.onnx` 268.0 MB. A default `snapshot_download` brings all of it. The service needs `model.safetensors` (267.8 MB) plus `vocab.txt` (0.23 MB) and three small JSON files: **about 269 MB**.
- Therefore "bake the weights" is only reasonable when it means "bake the files this service uses, at a pinned revision, with the hash verified". `scripts/fetch_weights.py` does that and checks the sha256 of `model.safetensors`.

The three variants (`opt-baked`, `opt-mount`, `opt-lazy`) run identical application code; only the source of the weights changes. Measured: baking the weights costs **627.1 MiB** of image size and cold-starts in **4.26 s**; mounting them costs **391.6 MiB** of image and cold-starts in **3.96 s**; fetching them at startup costs **391.6 MiB** of image and cold-starts in **7.20 s**, because every cold start pays for the download.

---

## 7. Measurements

Every cell below is a measured value from `results/<variant>.json` in the repository; nothing here is estimated. Cold start is wall time from `docker run` to the first HTTP 200 from `POST /predict`, median of ten trials.

<!-- TABLE1 -->
| Variant | Image size (MiB) | Build time, empty cache (s) | Cold start, median (s) | Cold start min / max (s) | Warm predict, median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive` | 6796.3 | 428.9 | 4.819 | 4.812 / 8.683 | 25.0 |
| `opt-baked` | 627.1 | 109.5 | 4.256 | 4.204 / 7.092 | 21.7 |
| `opt-mount` | 391.6 | 101.6 | 3.965 | 3.847 / 5.777 | 22.2 |
| `opt-lazy` | 391.6 | 109.0 | 7.196 | 6.939 / 9.414 | 21.5 |
| `naive-gpu` | 3508.0 | 72.6 | not measured (no GPU) | not measured | not measured |
<!-- /TABLE1 -->

**Cold-start breakdown.** The service prints timing marks, so the total splits into container start, imports (`torch`, `transformers`, `fastapi`), model load, and first inference:

<!-- TABLE2 -->
| Variant | Container start (s) | Imports (s) | Model load (s) | First inference (s) |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 0.11 | 2.69 | 1.72 | 0.09 |
| `opt-baked` | 0.38 | 2.33 | 1.33 | 0.07 |
| `opt-mount` | 0.33 | 2.15 | 1.23 | 0.06 |
| `opt-lazy` | 0.30 | 2.01 | 4.63 | 0.07 |
<!-- /TABLE2 -->

**What the numbers mean.** The image size falls by 91% and the build time by 74%, but the cold start barely moves: the naive image already loads its model in about the same time, so most of the cold start is the framework import and the weight load, not the CUDA libraries it carries. The decision that moves cold start is the weight strategy: baking costs 235.5 MiB of image and saves 0.29 s against a mount, while fetching at startup keeps the smallest image and adds about 3.2 s to every cold start. On a slower network that penalty grows; on this runner the Hub download came from a fast network, so the lazy figure here is a floor, not a worst case.

---

## 8. What was not measured

- **GPU initialization time.** Creating a CUDA context and loading kernels happens on the first call on a GPU. This host has no GPU, so it was not measured. Published figures vary by card and driver and were not verified here, so none are quoted.
- **GPU inference latency and GPU cold start.** Same reason. No CPU number in this report is presented as, or scaled into, a GPU number.
- **`naive-gpu` runtime behaviour.** The image is built and its size measured. It is not run.
- **Cold page cache.** Dropping the host page cache needs privileges a hosted runner may refuse. The harness attempts it and records whether it worked; if it did not, the numbers are cold-*container* numbers, not cold-page-cache numbers, and are labelled that way.
- **Network-bound image pull time.** Images are built locally on the measuring host, so pull time is excluded from cold start. In production the first pull of a multi-GB image is itself a cold-start cost, and it scales with the image sizes in section 3.

---

## 9. Reproducing this

```bash
git clone <repository>
cd <repository>
python -m venv .venv && . .venv/bin/activate
pip install "huggingface_hub==2.8.0"
python scripts/fetch_weights.py --out weights     # pinned revision, hash verified
python scripts/measure.py --variant naive         # then opt-baked, opt-mount, opt-lazy, naive-gpu
```

Every run writes `results/<variant>.json` with the raw trials. The GitHub Actions workflow runs all five variants in parallel and commits their results, so the numbers can be regenerated from a clean machine without a local Docker install.

Pinned inputs: `python:3.11-slim@sha256:0601b079…`, `torch==2.16.0+cpu`, `transformers==5.27.1`, `fastapi==0.168.5`, `uvicorn==0.58.0`, model revision `714eb0fa…`, `model.safetensors` sha256 `7c391983…`.

---

## 10. References

Registry measurements were read directly from the Docker Hub registry API (manifest layers, `linux/amd64`) on 2026-12-27; the manifest digests are stored in `results/base_images.json`.

- Docker, multi-stage builds: https://docs.docker.com/build/building/multi-stage/
- Docker, build cache: https://docs.docker.com/build/cache/
- Docker, build best practices: https://docs.docker.com/build/building/best-practices/
- Docker, cache optimization (cache mounts): https://docs.docker.com/build/cache/optimize/
- Hugging Face Hub, understand caching (`HF_HOME`, `HF_HUB_CACHE`): https://huggingface.co/docs/huggingface_hub/guides/manage-cache
- NVIDIA CUDA images and toolkit documentation: https://docs.nvidia.com/cuda/ , https://hub.docker.com/r/nvidia/cuda
- PyTorch, install selector (CPU wheel index): https://pytorch.org/get-started/locally/
- Model card, `distilbert-base-uncased-finetuned-sst-2-english`: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
