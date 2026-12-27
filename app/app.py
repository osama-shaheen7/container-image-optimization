"""Minimal transformer inference service used for the image-optimization study.

Two things matter here beyond serving:
  * every startup stage prints a JSON timing line, so cold start can be
    decomposed instead of guessed;
  * the model source is switchable (baked weights, mounted weights, or a
    pinned download at startup) so the three weight strategies are measured
    with the same application code.
"""
import json
import os
import time

_T0 = int(os.environ.get("T0_NS", "0")) / 1e9 or time.time()


def mark(name, **extra):
    print(json.dumps({"mark": name, "t": round(time.time() - _T0, 3), **extra}), flush=True)


mark("import_start")

import torch  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
mark("import_done", torch=torch.__version__, threads=torch.get_num_threads())

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
FETCH_AT_START = os.environ.get("FETCH_AT_START", "0") == "1"

state = {}


class PredictRequest(BaseModel):
    text: str


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def lifespan(_app):
    mark("model_load_start", source="hub" if FETCH_AT_START else MODEL_DIR)
    if FETCH_AT_START:
        kw = {"revision": REVISION}
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kw)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, **kw)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    state["tokenizer"] = tokenizer
    state["model"] = model
    mark("model_load_done")
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"ok": True, "loaded": "model" in state}


@app.post("/predict")
def predict(request: PredictRequest):
    started = time.time()
    with torch.inference_mode():
        inputs = state["tokenizer"](request.text, return_tensors="pt", truncation=True, max_length=128)
        logits = state["model"](**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    label = state["model"].config.id2label[int(probs.argmax())]
    if not state.get("first_inference_done"):
        state["first_inference_done"] = True
        mark("first_inference_done")
    return {"label": label, "score": round(float(probs.max()), 4), "infer_ms": round((time.time() - started) * 1000, 1)}
