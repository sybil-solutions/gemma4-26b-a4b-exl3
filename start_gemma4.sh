#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.chestnut_env"
export DEV="USB+NV"
export TGCU_CODE_MIB="24"
export TGCU_MAPPED_MIB="4"
export TGCU_POKE1="15"
export TGCU_TS_G="64"
export TGCU_TS_C="64"
export PYTHONPATH="$HOME/tg-strata-b5060:$HOME/gemma4-26b-a4b-exl3:$HOME/gemma4-26b-a4b-exl3/usb"
exec "$HOME/tinygrad/.venv/bin/python" "$HOME/gemma4-26b-a4b-exl3/serve.py" \
  --backend usb \
  --host 0.0.0.0 \
  --port 8080 \
  --model-id gemma-4-26b-a4b \
  --max-ctx 262144 \
  --spec dflash2 \
  --df2-block 6 \
  --tap-mode 2 \
  --df2-chain 3 \
  --swa-splits 4 \
  --full-splits 8
