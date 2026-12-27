#!/usr/bin/env python3
"""Build one image variant, then measure it on the local Docker daemon.

Every number this writes comes from a real command against a real daemon.
Nothing is estimated: if a measurement cannot be taken, the field is null and
the reason is recorded in "notes".
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PORT = int(os.environ.get("PORT", "8000"))
TRIALS = int(os.environ.get("TRIALS", "10"))
WARM_RUNS = int(os.environ.get("WARM_RUNS", "5"))
READY_TIMEOUT = int(os.environ.get("READY_TIMEOUT", "900"))
PAYLOAD = json.dumps({"text": "This movie was surprisingly good."}).encode()

VARIANTS = {
    "naive":     {"dockerfile": "Dockerfile.naive",     "target": None,     "run": True},
    "naive-gpu": {"dockerfile": "Dockerfile.naive-gpu", "target": None,     "run": False},
    "opt-baked": {"dockerfile": "Dockerfile",           "target": "baked",  "run": True},
    "opt-mount": {"dockerfile": "Dockerfile",           "target": "noload", "run": True, "mount": True},
    "opt-lazy":  {"dockerfile": "Dockerfile",           "target": "noload", "run": True, "fetch": True},
}


def sh(cmd, check=True, timeout=7200):
    proc = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError("command failed (%s): %s\n%s\n%s" % (proc.returncode, cmd, proc.stdout, proc.stderr))
    return proc


def host_info():
    info = {}
    try:
        info["storage_driver"] = sh("docker info -f '{{.Driver}}'").stdout.strip()
        info["driver_status"] = sh("docker info -f '{{.DriverStatus}}'").stdout.strip()[:400]
    except Exception:  # noqa: BLE001
        pass
    try:
        info["docker"] = sh("docker version --format '{{.Server.Version}}'").stdout.strip()
    except Exception as exc:  # noqa: BLE001
        info["docker"] = "unknown (%s)" % exc
    info["nproc"] = os.cpu_count()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    info["mem_total_gib"] = round(int(line.split()[1]) / 1048576, 1)
                    break
    except OSError:
        pass
    info["kernel"] = os.uname().release
    return info


def disk_free_gib(path="/"):
    st = os.statvfs(path)
    return round(st.f_bavail * st.f_frsize / 2**30, 1)


def drop_caches():
    """Best effort: hosted runners usually forbid this. Reported, never assumed."""
    if sh("sudo -n true", check=False).returncode != 0:
        return False, "no passwordless sudo"
    proc = sh("sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'", check=False)
    if proc.returncode != 0:
        return False, proc.stderr.strip()[:200] or "drop_caches failed"
    return True, "dropped"


def build(variant, cfg, tag):
    cmd = ["docker", "build", "--no-cache", "--progress=plain", "-f", os.path.join(ROOT, cfg["dockerfile"])]
    if cfg.get("target"):
        cmd += ["--target", cfg["target"]]
    cmd += ["-t", tag, ROOT]
    started = time.time()
    sh(cmd)
    return round(time.time() - started, 1)


def image_size(tag):
    """Three numbers, because they answer different questions: .Size is what the local
    image store reports (packed content on a containerd store), docker save is the
    archive a pull transfers (its layers stay compressed here, so it tracks .Size),
    and du inside the container is what actually occupies disk."""
    reported = int(sh(["docker", "image", "inspect", tag, "--format", "{{.Size}}"]).stdout.strip())
    saved = sh("docker save %s | wc -c" % tag).stdout.strip()
    unpacked = None
    try:
        out = sh(["docker", "run", "--rm", "--entrypoint", "/bin/sh", tag, "-c", "du -sb / 2>/dev/null | cut -f1"]).stdout.strip()
        unpacked = int(out) if out.isdigit() else None
    except Exception:  # noqa: BLE001
        unpacked = None
    return reported, round(reported / 2**20, 1), int(saved), unpacked


def image_layers(tag):
    out = sh(["docker", "history", tag, "--no-trunc", "--format", "{{.Size}}\t{{.CreatedBy}}"], check=False).stdout
    layers = []
    for line in out.splitlines():
        if "\t" not in line:
            continue
        size, created = line.split("\t", 1)
        layers.append({"size": size.strip(), "created_by": created.strip()[:220]})
    return layers


def post_predict(timeout=5.0):
    req = urllib.request.Request(
        "http://127.0.0.1:%d/predict" % PORT, data=PAYLOAD,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def parse_marks(log_text):
    marks = {}
    for line in log_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if "mark" in item:
            marks[item["mark"]] = item.get("t")
    return marks


def one_trial(variant, cfg, tag, index, caches_dropped):
    name = "coldstart-%s-%d" % (variant, index)
    sh(["docker", "rm", "-f", name], check=False)
    args = ["docker", "run", "-d", "--name", name, "-p", "%d:8000" % PORT,
            "--cpus", "2", "--memory", "4g"]
    if cfg.get("mount"):
        args += ["-v", os.path.join(ROOT, "weights") + ":/models:ro"]
    if cfg.get("fetch"):
        args += ["-e", "FETCH_AT_START=1", "-e", "HF_HOME=/tmp/hf"]
    args += [tag]
    started = time.time()
    sh(args)
    first = None
    body = None
    while time.time() - started < READY_TIMEOUT:
        try:
            body = post_predict(timeout=3)
            first = time.time() - started
            break
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            time.sleep(0.05)
    if first is None:
        logs = sh(["docker", "logs", name], check=False).stdout
        sh(["docker", "rm", "-f", name], check=False)
        return {"trial": index, "error": "no 200 from /predict within %ss" % READY_TIMEOUT, "logs_tail": logs[-2000:]}
    warm = []
    for _ in range(WARM_RUNS):
        t0 = time.time()
        try:
            post_predict(timeout=30)
        except Exception as exc:  # noqa: BLE001
            warm.append({"error": str(exc)[:120]})
            continue
        warm.append(round((time.time() - t0) * 1000, 1))
    logs = sh(["docker", "logs", name], check=False).stdout
    sh(["docker", "rm", "-f", name], check=False)
    marks = parse_marks(logs)
    last_mark = max([v for v in marks.values() if isinstance(v, (int, float))], default=None)
    return {
        "trial": index,
        "caches_dropped": caches_dropped,
        "cold_start_s": round(first, 3),
        "response": body,
        "marks_s": marks,
        "startup_overhead_s": round(first - last_mark, 3) if last_mark is not None else None,
        "warm_predict_ms": warm,
    }


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    mid = n // 2
    return round(ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    args = ap.parse_args()
    variant = args.variant
    cfg = VARIANTS[variant]
    tag = "glynac/%s:measured" % variant
    os.makedirs(RESULTS, exist_ok=True)

    record = {
        "variant": variant,
        "dockerfile": cfg["dockerfile"],
        "target": cfg.get("target"),
        "image": tag,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": host_info(),
        "trials_planned": TRIALS if cfg["run"] else 0,
        "notes": [],
        "disk_free_gib_before": disk_free_gib(),
    }

    record["build_seconds"] = build(variant, cfg, tag)
    size_bytes, size_mib, saved_bytes, unpacked_bytes = image_size(tag)
    record["image_size_bytes"] = size_bytes
    record["image_size_mib"] = size_mib
    record["image_save_bytes"] = saved_bytes
    record["image_save_mib"] = round(saved_bytes / 2**20, 1)
    record["rootfs_bytes"] = unpacked_bytes
    record["rootfs_mib"] = round(unpacked_bytes / 2**20, 1) if unpacked_bytes else None
    record["layers"] = image_layers(tag)
    record["disk_free_gib_after_build"] = disk_free_gib()

    if cfg["run"]:
        dropped, why = drop_caches()
        if not dropped:
            record["notes"].append("page cache drop unavailable on this runner (%s); cold start is cold-container, not cold-page-cache" % why)
        trials = []
        for i in range(1, TRIALS + 1):
            trials.append(one_trial(variant, cfg, tag, i, dropped))
            print("trial %d: %s" % (i, trials[-1].get("cold_start_s", trials[-1].get("error"))), flush=True)
        record["trials"] = trials
        good = [t["cold_start_s"] for t in trials if "cold_start_s" in t]
        record["cold_start_median_s"] = median(good)
        record["cold_start_iqr_s"] = [round(statistics.quantiles(good, n=4)[0], 3), round(statistics.quantiles(good, n=4)[2], 3)] if len(good) >= 4 else None
        record["cold_start_min_s"] = min(good) if good else None
        record["cold_start_max_s"] = max(good) if good else None
        warm_all = [v for t in trials for v in t.get("warm_predict_ms", []) if isinstance(v, (int, float))]
        record["warm_predict_median_ms"] = median(warm_all)
        record["warm_predict_runs"] = len(warm_all)
    else:
        record["notes"].append("built and measured for size only; this host has no GPU, so the image was not run")

    path = os.path.join(RESULTS, "%s.json" % variant)
    with open(path, "w") as fh:
        json.dump(record, fh, indent=2)
    print(json.dumps({k: record[k] for k in ("variant", "build_seconds", "image_size_mib", "cold_start_median_s", "warm_predict_median_ms") if k in record}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
