@echo off
rem Experiment dashboard: http://127.0.0.1:8765 (close this window to stop the dashboard)
cd /d "%~dp0"
python xgb_study\dashboard.py --open
pause
