#!/usr/bin/env bash
# Reproduces every table, figure and the report (~10 min on one CPU core).
set -e
python run_real.py --gamma 10 --tag base
python run_real.py --gamma 3  --tag gamma3
python run_real.py --gamma 30 --tag gamma30
python checks_real.py
python analyze_real.py
python make_report_real.py                 # -> report.pdf
