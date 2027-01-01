#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -u server.py --port "${1:-8790}" --open
