@echo off
REM Runs the automated checks (entity extraction and multi-turn behaviour). Output: logs\tests_log.txt
cd /d "%~dp0"
if not exist logs mkdir logs
.venv\Scripts\python -m pytest tests -q > logs\tests_log.txt 2>&1
type logs\tests_log.txt
echo.
echo Finished. You can close this window.
pause
