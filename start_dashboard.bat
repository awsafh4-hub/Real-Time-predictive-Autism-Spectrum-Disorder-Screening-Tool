@echo off
rem Double-click to start the FYP dashboard. It opens in your browser at http://localhost:8501
rem Keep this black window open while you use the dashboard; close it to stop the dashboard.
cd /d "%~dp0"
python -m streamlit run 7_dashboard.py
pause
