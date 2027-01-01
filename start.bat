@echo off
chcp 65001 >nul
title HFSS-Optimizer v2.0 Dashboard
cd /d "%~dp0"
python -u server.py --port 8790 --open
