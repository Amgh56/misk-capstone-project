#!/usr/bin/env bash
# Start the web demo on http://localhost:7860
set -euo pipefail
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ehaa
exec uvicorn app:app --host 0.0.0.0 --port "${PORT:-7860}"
