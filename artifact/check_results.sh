#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python3 check_results.py
PYTHONPATH=src python3 -m pytest -q
