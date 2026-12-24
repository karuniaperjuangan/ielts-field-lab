#!/bin/bash
# Usage: bash start.sh          start the app
#        bash start.sh check    test the real models on this Mac
#        bash start.sh prepare-onnx   install ONNX Runtime and export the tiny test model
#        bash start.sh onnx           run the local ONNX service (in its own Terminal)
set -e
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Darwin arm64" ]; then echo "This app needs a Mac with an M-series chip."; exit 1; fi

if [ ! -f .venv/ready ] || [ requirements.txt -nt .venv/ready ]; then
  PY=""
  for v in 3.13 3.12 3.11; do command -v python$v >/dev/null && PY=python$v && break; done
  if [ -z "$PY" ]; then echo "Python is missing. Run:  brew install python@3.12   then start again."; exit 1; fi
  echo "Installing. This happens on first start and after updates."
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  touch .venv/ready
fi

if [ -f .env ]; then set -a; . ./.env; set +a; fi
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1

if [ "$1" = "check" ]; then exec .venv/bin/python app/check.py; fi
if [ "$1" = "prepare-onnx" ]; then
  .venv/bin/pip install -q -r requirements-onnx.txt
  .venv/bin/pip uninstall -q -y kernels      # left over from transformers 5, conflicts after the downgrade
  exec .venv/bin/python app/onnx_service.py prepare
fi
if [ "$1" = "onnx" ]; then exec .venv/bin/python app/onnx_service.py serve; fi

(sleep 2; open "http://127.0.0.1:${PORT:-8321}") &
exec .venv/bin/python app/server.py
