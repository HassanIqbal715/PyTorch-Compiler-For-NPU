#!/usr/bin/env bash
set -euo pipefail

IREE_EMUNPU_TRACE=1 uv run run_on_emunpu.py
