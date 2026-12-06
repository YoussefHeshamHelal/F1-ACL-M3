@echo off
REM Intent classifier evaluation (test). Output: logs\intent_test_log.txt and eval\results\
cd /d "%~dp0"
if not exist logs mkdir logs
echo Running the intent classifier test ... (about a minute)
.venv\Scripts\python -m eval.eval_intents --test > logs\intent_test_log.txt 2>&1
type logs\intent_test_log.txt
echo.
echo Finished. You can close this window.
pause
