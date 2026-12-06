@echo off
REM Intent classifier evaluation (tuning). Output: logs\intent_tuning_log.txt and eval\results\
cd /d "%~dp0"
if not exist logs mkdir logs
echo Running the intent classifier tuning ... (about a minute)
.venv\Scripts\python -m eval.eval_intents --tune > logs\intent_tuning_log.txt 2>&1
type logs\intent_tuning_log.txt
echo.
echo Finished. You can close this window.
pause
