#!/usr/bin/env bash
# Etapa 5: teste, uma única vez, com a rede de maior S na validação, e o S com a métrica oficial.
set -euo pipefail
cd "$(dirname "$0")"
uv run python 5_teste.py
uv run python escore.py
