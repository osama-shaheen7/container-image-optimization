# Container image optimization for AI workloads

A small transformer inference service, shipped two ways: the image most projects end up with, and an optimized image built from the same application code. Image size, build time and cold start are measured on a real Docker daemon. Every number here comes from a command that ran; where a number could not be measured it says **not measured** and gives the reason.

Task: Glynac AI DevOps internship, "Container image optimization for AI workloads".

---

## 1. Summary

- **Measured before/after.** On disk (`du` inside the container) the naive image is **10,342.8 MiB (10.1 GiB)** and the optimized image is **1,695.6 MiB**: 84% less. As packed content, which is what `docker image inspect` reports on this store and what a pull transfers, it is **6,796.2 MiB against 627.1 MiB**, 91% less. Build time falls from **317.1 s to 112.2 s**. Cold start does **not** reliably improve: **2.878 s** for the naive image against **4.488 s** for the optimized one in this run, and **4.819 s** against **4.256 s** in an earlier run of the same workflow. The ranking flips between runs, so this report claims no cold-start win from the optimizations and says why in section 7.
- The naive image carries CUDA and Triton packages a CPU service never loads. torch 2.16.0 on Linux declares `cuda-toolkit[cudart,cufft,cufile,cupti,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2`, `cuda-bindings`, six `nvidia-*` packages and `triton` as install requirements (PyPI metadata). The wheel files I sized come to **2.09 GB beside the 547.1 MB torch wheel**: nvidia-cublas 404.9 MB, nvidia-cudnn-cu13 516.8 MB, nvidia-nccl-cu13 305.1 MB, nvidia-cusolver 227.9 MB, nvidia-nvshmem-cu13 182.1 MB, nvidia-cusparselt-cu13 170.1 MB, triton 285.8 MB. The cuda-toolkit component wheels (cufft, cupti, nvrtc, cusparse and others) add more on top; I did not size each of them, so the total is a lower bound. The CPU index avoids all of them, and keeps torch itself.
- The naive image also keeps pip's download cache inside the image, because nothing tells pip to discard it. That is a second, separate cost that has nothing to do with CUDA.
- **CUDA base images are where GPU images usually lose the most, and none of it is needed for pip-installed PyTorch.** Registry measurement: `nvidia/cuda:12.4.1-devel-ubuntu22.04` is 4,112 MB compressed against 1,466 MB for `-runtime`, and the devel-only toolchain layer alone is 2,646 MB. A pip-installed PyTorch carries its own CUDA libraries, so it needs the driver on the host, not a CUDA base image at all. This is background for GPU builds; it is not one of the variants measured below.
- Weights are the third cost. The distilbert SST-2 repository is 1,340 MB across five framework copies; the service needs 269 MB of it. Baking the whole snapshot would add about 1 GB the image can never use.

---

## 2. Method

**Application.** One FastAPI service, `POST /predict` with a short text and a distilbert SST-2 sentiment classification, CPU inference. The same `app/` code runs in every image.

**Images compared.**

| Variant | Base | What it represents |
| --- | --- | --- |
| `naive` | `python:3.11` (full) | The pattern most projects start from: `pip install torch transformers` unpinned, single stage, root, pip cache kept, no cleanup |
| `opt-baked` | `python:3.11-slim` pinned by digest | Optimized: multi-stage, CPU wheel index, pinned direct dependencies, safetensors only, non-root, weights baked |
| `opt-mount` | same as `opt-baked` | Same image without weights, `/models` bind-mounted |
| `opt-lazy` | same as `opt-baked` | Same image without weights, downloaded from the Hub at startup at a pinned revision |
| `naive-gpu` | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | The realistic "use the vendor image" starting point for a GPU service. Built and measured for size only, deliberately not run |

**Measurements.** Image size is reported three ways because they answer different questions: what the local image store reports (`docker image inspect .Size`), what a `docker save` archive contains, and what actually occupies the filesystem (`du -sb /` inside the container). On this runner's containerd store the save archive matches the store-reported figure because the layers are kept compressed; the two are the pull-side number, and only `du` is disk size. Build time is one `docker build --no-cache` per variant, timed wall-clock, on a fresh runner. Cold start is wall time from `docker run` to the first HTTP 200 from `POST /predict` carrying a real inference result: ten trials per variant, median with min, max and interquartile range. Warm latency is the median of five further predictions in the same container. The service prints its own timing marks (entrypoint start, imports done, model loaded, first inference done) so a cold start can be split into stages rather than guessed.

**Fairness.** Same model revision and weight files, same thread limits (`OMP_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), same container limits (`--cpus 2 --memory 4g`), same request payload. Download time is never counted as inference time.

**What is not controlled, and matters.** The four runnable variants each ran in their own job on their own runner, in parallel. The runners have the same vCPU count and memory, but not the same CPU model: the five jobs landed on four different Intel and AMD parts, which the table in section 7 shows. They are also separate machines. Timing differences between variants therefore include hardware differences, and a 0.3 s difference is not attributable to the image. Every variant records whether the page cache was dropped before each trial, and the raw trials are in `results/<variant>.json` so the spread can be checked rather than trusted.

---

## 3. CUDA base images: base, runtime, devel

NVIDIA publishes three flavours, and the tag carries the flavour: `<cuda>-<flavour>-<distro>`, with an optional add-on such as `cudnn`.

- **base** carries the CUDA runtime (`libcudart`) and the forward-compatibility package.
- **runtime** adds the CUDA math and communication libraries (`libcublas`, `libcusparse`, `libnpp`, `libnccl`, `cuda-nvtx`).
- **devel** adds the toolchain: `nvcc`, CUDA headers and static libraries, `cuda-gdb`, the Nsight tools.

Measured from the registry on 2026-12-27, compressed, `linux/amd64`, layer sizes summed from each image manifest:

| Image | Compressed | Ratio to the plain runtime variant |
| --- | ---: | ---: |
| `ubuntu:22.04` | 29.9 MB | |
| `python:3.11-slim` | 45.7 MB | |
| `python:3.11` | 410.9 MB | 9.0x `python:3.11-slim` |
| `nvidia/cuda:12.4.1-base-ubuntu22.04` | 91.8 MB | 0.06x `-runtime` |
| `nvidia/cuda:12.4.1-runtime-ubuntu22.04` | 1,466.1 MB | 1.00x |
| `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` | 2,136.2 MB | 1.46x `-runtime` (cuDNN adds 670.1 MB) |
| `nvidia/cuda:12.4.1-devel-ubuntu22.04` | 4,112.4 MB | 2.80x `-runtime` |
| `nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04` | 4,782.6 MB | 2.24x `-cudnn-runtime` |
| `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | 3,337.9 MB | |

In the devel image the single largest layer is 2,646 MB and it is the layer runtime does not have: compilers, headers and static libraries that a serving container never executes.

**Which one to use.** It depends on who provides the CUDA libraries:

- If PyTorch comes from pip, the wheels ship their own CUDA runtime libraries, and the container needs only a compatible driver on the host (PyTorch's own guidance: https://pytorch.org/get-started/locally/). A CUDA base image then duplicates libraries the wheels already carry. That is why the optimized image here starts from `python:3.11-slim` even though the report is about GPU workloads: the CPU variant is the one being measured, and the same reasoning applies to the GPU variant.
- If the application links against system CUDA libraries, or the framework expects them from the system (some TensorRT and Triton deployments), use `-runtime` and keep `-devel` for the build stage only.

Pinning: reference digests, not tags. The digests used are in `results/base_images.json` and in the Dockerfile.

---

## 4. Layer caching

Three documented facts, and what this repository does and does not demonstrate about them.

**Layer order decides what gets rebuilt.** Each instruction is a layer and a changed layer invalidates everything after it (https://docs.docker.com/build/cache/). The optimized Dockerfile therefore installs torch first, then the requirements file, then the application code: the two slow layers sit above everything that changes often. The user and `/models` are created before the application files are copied, so a code edit does not rerun them. One honest caveat: in the `baked` target the weights are copied after the application, so a code edit there re-copies the 269 MB weights layer too; the `noload` target rebuilds only the application layer. Reordering would fix it, and was not done because every image here has already been measured in this order.

**`apt-get update` and `apt-get install` belong in one `RUN`, with the lists removed in the same layer.** Layers are additive: deleting a file in a later layer does not shrink the earlier one. The optimized image installs no packages at all, so this rule is documented here but not exercised by the Dockerfile.

**BuildKit cache mounts keep the pip cache out of the image** (https://docs.docker.com/build/cache/optimize/). `RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked` persists downloaded wheels between builds without committing them. The naive image does the opposite: plain `pip install` writes its wheel cache into the layer, so the downloaded wheels ship inside the image.

**What is not measured here:** the effect on rebuild time. A fair measurement needs the same runner, a warmed cache mount and then a single-line code edit, and hosted runners do not carry a cache mount between jobs without extra arrangement. The report makes no claim about rebuild speed.

---

## 5. Multi-stage builds

The pattern used here: a `builder` stage creates a virtualenv at `/opt/venv` and installs into it; the final stage starts from the same base and copies only `/opt/venv` and the application.

**What it actually buys in this image, stated plainly.** `python:3.11-slim` ships no C compiler, and nothing here compiles anything, so multi-stage does not remove a toolchain that was never installed. What it does remove is everything pip leaves outside the venv: its download cache, its temporary build directories, and any file the install writes outside `/opt/venv`. It also makes the runtime image's contents explicit: the venv and the application, nothing else. An earlier draft of this report claimed the toolchain was the saving; it is not, and the layer breakdown in section 7 shows where the size actually goes.

Four pitfalls decide whether copying a venv works, and the Dockerfile is written around them:

1. **Absolute paths.** A venv records its own prefix; copied to a different path, entry points break. Both stages use `/opt/venv`.
2. **Same base, same ABI.** A venv built on one distribution and copied into another risks a `glibc` or `libstdc++` mismatch that only appears at import time. Both stages use the same pinned digest, which also matches the wheels' manylinux tag.
3. **The right wheels.** `pip install torch` on Linux resolves the CUDA build. For a CPU service that is several GB of unused libraries, so the optimized image installs from the CPU wheel index and pins `torch==2.16.0+cpu`. For a GPU service the pin has to match the driver on the host and, if a CUDA base is used, its CUDA version.
4. **Multi-stage does not shrink anything by itself.** If both stages carry the same dependencies, the final image is the same size with more moving parts.

---

## 6. Model weight handling

| | Image size | Cold start | Reproducibility | Air-gapped |
| --- | --- | --- | --- | --- |
| Baked into the image | + the weight files, once per weight change | No network at start | High: the image digest covers the weights | Works |
| Mounted volume | Weights are not in the image at all | Depends on the storage behind the mount | High if the volume is versioned | Works |
| Downloaded at startup | Smallest image | Adds a download to every cold start | Only if the revision is pinned | Fails without a mirror |

Two facts shape this section.

The distilbert SST-2 repository is **1,340 MB** in total: `model.safetensors` 267.8 MB, `pytorch_model.bin` 267.8 MB, `tf_model.h5` 268.0 MB, `rust_model.ot` 267.9 MB, `onnx/model.onnx` 268.0 MB. A default `snapshot_download` brings all of it. The service needs `model.safetensors` (267.8 MB), `vocab.txt` (0.23 MB), `config.json` and three small tokenizer files: **269 MB**.

The repository has no root `tokenizer.json`, only `vocab.txt`, so a current `transformers` build may not build a fast tokenizer from it. `scripts/fetch_weights.py` takes the repository's own `onnx/tokenizer.json` (711 KB, the same tokenizer for the same vocabulary) and saves it under the name `transformers` expects. It also pins the revision and verifies the sha256 of `model.safetensors` (7c391983…). Verification happens in that script, at fetch time; the build does not re-check the hash, so a build from a pre-populated `weights/` directory trusts whatever is there.

The three variants run identical application code; only the source of the weights changes. Measured: baked **627.1 MiB** packed (**1,695.6 MiB** on disk) with a **4.488 s** cold start; mounted **391.6 MiB** (**1,436.4 MiB** on disk) with **3.268 s**; fetched at startup **391.6 MiB** (**1,439.9 MiB** on disk) with **5.668 s**. The two smaller images differ from the baked one by 235.5 MiB packed, which is the weight files, and the startup fetch added 2.4 s to every cold start in this run.

---

## 7. Measurements

Host: GitHub Actions `ubuntu-latest`, Docker 29.4.2, 4 vCPU, 15.3 to 15.6 GiB RAM, no GPU. **The CPU models differed between jobs**, so timing differences between variants include hardware differences:

| Variant | CPU model, run two |
| --- | --- |
| `naive` | Intel Xeon 6975P-C |
| `opt-baked` | AMD EPYC 7763 |
| `opt-mount` | Intel Xeon 6973P-C |
| `opt-lazy` | AMD EPYC 9V74 |
| `naive-gpu` | AMD EPYC 9V74 |

Each result file records its own host facts in `results/<variant>.json`. The page cache was dropped before every trial on every runner (the harness records the outcome, and no result carries a "drop unavailable" note).

Sizes: "store" is `docker image inspect .Size`, "tar" is the `docker save` archive (same order of magnitude because this store keeps layers compressed), "rootfs" is `du -sb /` measured inside the running container, which is the image plus the container's writable layer and anything mounted into it, so for the mounted variant it is not image-only; it is the closest available measure of what the image costs on disk, not a pure image figure.

<!-- TABLE0 -->
| Variant | store-reported (MiB) | docker save tar (MiB) | rootfs, du (MiB) |
| --- | ---: | ---: | ---: |
| `naive` | 6796.2 | 6796.3 | 10342.8 |
| `opt-baked` | 627.1 | 627.2 | 1695.6 |
| `opt-mount` | 391.6 | 391.6 | 1436.4 |
| `opt-lazy` | 391.6 | 391.6 | 1439.9 |
| `naive-gpu` | 3508.0 | 3508.0 | 6466.5 |
<!-- /TABLE0 -->

Cold start and build:

<!-- TABLE1 -->
| Variant | Build, empty cache (s) | Cold start median (s) | min / max (s) | IQR (s) | Warm predict median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive` | 317.1 | 2.878 | 2.846 / 4.713 | 2.847–2.903 | 13.9 |
| `opt-baked` | 112.2 | 4.488 | 4.434 / 6.669 | 4.468–4.506 | 23.2 |
| `opt-mount` | 98.8 | 3.268 | 3.256 / 5.558 | 3.257–3.320 | 18.3 |
| `opt-lazy` | 102.3 | 5.668 | 5.565 / 7.697 | 5.612–5.732 | 21.4 |
| `naive-gpu` | 91.5 | not measured (not run) | not measured | not measured | not measured |
<!-- /TABLE1 -->

Cold-start breakdown, median across the ten trials, seconds:

<!-- TABLE2 -->
| Variant | Container start (s) | Imports (s) | Model load (s) | First inference (s) | Unaccounted (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive` | 0.07 | 1.64 | 1.00 | 0.05 | 0.10 |
| `opt-baked` | 0.37 | 2.47 | 1.37 | 0.07 | 0.17 |
| `opt-mount` | 0.27 | 1.76 | 1.04 | 0.04 | 0.13 |
| `opt-lazy` | 0.30 | 2.00 | 3.14 | 0.05 | 0.15 |
<!-- /TABLE2 -->

**How to read the breakdown.** "Container start" is entrypoint start, measured from inside the container. "Imports" is `torch`, `transformers`, `fastapi`. "Model load" is the tokenizer and weights. "First inference" is the first forward pass. "Unaccounted" is the difference between these marks and the externally measured cold start: the harness polls every 50 ms and uvicorn has to bind and serve before the first request is answered, so a few hundredths to two tenths of a second are not attributed to a stage.

**The workflow was run twice, and the cold-start ranking changed between runs.** Run one is https://github.com/osama-shaheen7/container-image-optimization/actions/runs/52110485824 and run two is https://github.com/osama-shaheen7/container-image-optimization/actions/runs/52112589908. The optimized Dockerfile and the harness were revised between them (layer order, build targets, `HF_HOME`, directory ownership, and the size measurement itself), so neither set is an exact repeat; `Dockerfile.naive` itself did not change. A third run was triggered later by a harness edit, and its files are in history too; the `results/` files committed here are the run-two ones, restored deliberately so they match the tables below. Each run's files sit at the commits its own jobs made. Median cold start, seconds:

| Variant | First run | Second run (the table above) |
| --- | ---: | ---: |
| `naive` | 4.819 | 2.878 |
| `opt-baked` | 4.256 | 4.488 |
| `opt-mount` | 3.965 | 3.268 |
| `opt-lazy` | 7.196 | 5.668 |

Within a run the spread is tight: the interquartile range of ten trials is a few hundredths of a second. Between runs the figures move much more, and the naive and optimized images swap places. Because the optimized build also changed between the runs, the two runs are not a controlled comparison of that difference; run one is reported as context, and the honest reading is that cold-start differences of this size are not established either way. The runners are separate machines with different CPUs, which is one plausible source. Two consequences, and the report holds to both: no cold-start win is claimed for the optimizations, and only differences that survive both runs are treated as real.

**What does survive both runs** is the weight strategy. Fetching weights at startup cost about 3.2 s more than a mount in the first run and about 2.4 s in the second, every time, in the model-load stage: that is a download that a baked or mounted image never pays. Baking versus mounting is the smaller trade: 235.5 MiB of packed image (about 259 MiB on disk). Within run two, mounting was 1.22 s faster than baking. Run one showed 0.29 s the same way, but it used a different optimized build, so it is context rather than confirmation; the direction is reported, the size of the gap is not.

**Where the size actually goes.** The naive image's layer list in `results/naive.json` shows the shape of the problem: one 9.44 GB layer from `RUN pip install torch transformers fastapi uvicorn`, which holds the resolved CUDA wheels and pip's download cache together, plus a 269 MB weights layer, on a base whose layers total about 1.2 GB unpacked (410.9 MB compressed in the registry, which is the figure quoted in section 3). The optimized image has no CUDA wheels and no pip cache; its largest layer is the copied virtualenv at 1.37 GB, with the 269 MB weights behind it and an 88 MB Debian base layer below. The attribution is therefore direct rather than inferred, though the wheel cache and the CUDA wheels are inside the same layer and are not separated from each other.

**What is not established.** The report does not claim that the CUDA libraries are why the naive image is slower or faster at startup: this experiment never isolates that, and the two runs disagree anyway.

---

## 8. What the Dockerfile does, and what was not measured

**The optimized Dockerfile, line by line.** `builder` creates `/opt/venv` and installs torch from the CPU index, then the pinned requirements, each with a pip cache mount. `runtime` copies that venv, creates the non-root user (uid 10001) plus `/models` and `/tmp/hf` with the right owner, then copies the two application files with `--chown`. `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out of the image; `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `TORCH_NUM_THREADS` pin the thread count so measurements are comparable across images; `HEALTHCHECK` waits up to 180 s before failing a container that is still loading. Two targets: `noload` (no weights, for a mount or a startup fetch) and `baked` (weights in the image), with `baked` last so a plain `docker build .` produces a self-contained image.

**Not measured.**

- **GPU initialisation and GPU inference.** This host has no GPU. No CPU number here is presented as, or scaled into, a GPU number.
- **`naive-gpu` runtime behaviour.** It was built and its size measured; it was deliberately not run. It would run on CPU, and that number was skipped on purpose: the point of that variant is the starting size of a vendor GPU image, and a CPU run of a CUDA image would invite a comparison the experiment does not support. It is also not a like-for-like size comparison with `naive`: it is torch 2.5.1 with CUDA 12.4 and cuDNN bundled, while `naive` resolves torch 2.16.0 with CUDA 13 wheels.
- **Cold page cache, when the runner refuses it.** The harness attempts it and records whether it worked; a failed attempt would be noted in the result file, and the numbers would then be cold-container only. No variant carries that note.
- **Rebuild time with a warm cache.** See section 4.
- **Pull time.** Images are built locally, so a production first pull is excluded. In production the pull of a multi-GB image is itself a cold-start cost, and it scales with the sizes in section 7.

**Not tried, and why.** ONNX Runtime and quantization (the repository does ship ONNX weights) would cut both size and CPU latency, but they change the inference engine, and this task is about the image, not the model. Trimming torch's bundled headers and tests is possible but unsupported by PyTorch and breaks on upgrade. zstd layer compression and lazy layer pulling are registry/runtime features, not Dockerfile changes, and neither can be measured on a GitHub runner without a registry of our own.

---

## 9. Reproducing this

```bash
git clone https://github.com/osama-shaheen7/container-image-optimization
cd container-image-optimization
python -m venv .venv && . .venv/bin/activate
pip install "huggingface_hub==2.8.0"
python scripts/fetch_weights.py --out weights     # pinned revision, hash verified
python scripts/measure.py --variant naive         # then opt-baked, opt-mount, opt-lazy, naive-gpu
```

Every run writes `results/<variant>.json` with the raw trials. The GitHub Actions workflow runs all five variants and commits their results, so the numbers can be regenerated from a clean machine without a local Docker install.

**Reproducibility, and what it rests on.** Four things are fixed so that a rebuild produces the same image:

1. **The base image**, by digest: `python:3.11-slim@sha256:0601b079…`.
2. **Every Python dependency, direct and transitive, with a hash for every artifact.** `app/requirements.txt` pins the four direct dependencies; `Dockerfile.lock` resolves the full set on the same base image and same Python and writes `app/requirements.lock.txt`, where every line is pinned and carries `--hash=sha256:…`. The runtime image installs with `pip install --require-hashes -r app/requirements.lock.txt`, so a build either matches that set exactly or fails: pip will not substitute a version or accept an artifact whose hash differs.
3. **The model revision and the weight file**, by commit and sha256: revision `714eb0fa…`, `model.safetensors` sha256 `7c391983…`, verified by `scripts/fetch_weights.py` at fetch time.
4. **The measurement harness**, in `scripts/measure.py`, versioned with the results it produced.

To verify the lock rather than trust it: run `pip install --require-hashes -r app/requirements.lock.txt` in any Python 3.11 environment and watch it refuse anything that does not match; or regenerate it with `docker build -f Dockerfile.lock -t lock . && docker run --rm -v "$PWD/out:/out" lock` and diff the result. A rebuild that resolves differently now fails loudly instead of silently producing a different image.

One honest limit remains outside the lock: the runner's CPU model and the network are not fixed, which is why the timing numbers carry the spread reported in section 7.

---

## 10. References

Registry measurements were read from the Docker Hub registry API (manifest layers, `linux/amd64`) on 2026-12-27; digests are in `results/base_images.json`.

- Docker, multi-stage builds: https://docs.docker.com/build/building/multi-stage/
- Docker, build cache and layer invalidation: https://docs.docker.com/build/cache/
- Docker, cache mounts: https://docs.docker.com/build/cache/optimize/
- Docker, build best practices: https://docs.docker.com/build/building/best-practices/
- Hugging Face Hub caching (`HF_HOME`, `HF_HUB_CACHE`): https://huggingface.co/docs/huggingface_hub/guides/manage-cache
- PyTorch install selector (CPU index, CUDA wheel contents): https://pytorch.org/get-started/locally/
- NVIDIA CUDA images: https://hub.docker.com/r/nvidia/cuda and https://docs.nvidia.com/cuda/
- Model card: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
