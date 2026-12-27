#!/usr/bin/env python3
"""Fetch only the files the service needs, at a pinned revision, and verify the
weight hash.

A plain snapshot_download of this repository pulls ~1.34 GB of framework copies
(pytorch_model.bin, tf_model.h5, rust_model.ot, onnx/model.onnx) that this service
can never use. It also has no root tokenizer.json, only vocab.txt, so a modern
transformers build cannot always build a fast tokenizer from it. The tokenizer is
therefore taken from the repository's own onnx/tokenizer.json, which is the same
tokenizer for the same vocabulary, and saved under the name transformers expects.
"""
import argparse
import hashlib
import os
import shutil
import sys

from huggingface_hub import hf_hub_download

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
WEIGHTS_SHA256 = "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa"

# repo file -> name in the model directory
FILES = {
    "model.safetensors": "model.safetensors",
    "config.json": "config.json",
    "tokenizer_config.json": "tokenizer_config.json",
    "vocab.txt": "vocab.txt",
    "onnx/tokenizer.json": "tokenizer.json",
    "onnx/special_tokens_map.json": "special_tokens_map.json",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for repo_path, local_name in FILES.items():
        fetched = hf_hub_download(repo_id=MODEL_ID, filename=repo_path, revision=REVISION, local_dir=args.out)
        target = os.path.join(args.out, local_name)
        if os.path.abspath(fetched) != os.path.abspath(target):
            shutil.copyfile(fetched, target)
        size = os.path.getsize(target)
        total += size
        print("fetched %-40s %12d bytes" % (local_name, size))
    # hf_hub_download keeps the repository's own path (onnx/tokenizer.json);
    # drop that leftover directory so the image carries no duplicate files.
    leftover = os.path.join(args.out, "onnx")
    if os.path.isdir(leftover):
        shutil.rmtree(leftover)
    weight = os.path.join(args.out, "model.safetensors")
    digest = sha256(weight)
    if digest != WEIGHTS_SHA256:
        print("HASH MISMATCH", digest, "!=", WEIGHTS_SHA256, file=sys.stderr)
        return 1
    print("verified model.safetensors sha256", digest)
    print("total model directory: %d bytes (%.1f MB)" % (total, total / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
