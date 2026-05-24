#!/bin/bash
set -e
cd "$(dirname "$0")"
[ -f venv/bin/activate ] && source venv/bin/activate
python main.py
