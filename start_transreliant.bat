@echo off
setlocal
start "TransReliant Live Services" /D "%~dp0" cmd /k "py run_live_system.py"
timeout /t 3 /nobreak >nul
start "TransReliant Dashboard" /D "%~dp0" cmd /k "py -m streamlit run src/dashboard/dashboard.py"
echo.
echo TransReliant has started in two windows.
echo Keep the Live Services window open for continuous collection, matching, forecasting and transfer-risk calculation.
echo Close that window or press Ctrl+C in it to stop the live workers.
endlocal
