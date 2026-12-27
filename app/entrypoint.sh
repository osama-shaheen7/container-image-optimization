#!/bin/sh
# T0_NS is the anchor every in-process timing mark is measured from.
export T0_NS="$(date +%s%N)"
export PYTHONUNBUFFERED=1
exec uvicorn app:app --host 0.0.0.0 --port 8000 --log-level warning
