@echo off
REM Part A in one go: development-set tuning, the frozen test set, then all automated checks.
REM Output: logs\part_a_checks_log.txt and eval\results\
cd /d "%~dp0"
if not exist logs mkdir logs
echo Running Part A: tuning, test set and automated checks ... (about two minutes)
echo ===== TUNING (development set) ===== > logs\part_a_checks_log.txt
.venv\Scripts\python -m eval.eval_intents --tune >> logs\part_a_checks_log.txt 2>&1
echo ===== TEST (frozen test set) ===== >> logs\part_a_checks_log.txt
.venv\Scripts\python -m eval.eval_intents --test >> logs\part_a_checks_log.txt 2>&1
echo ===== AUTOMATED CHECKS ===== >> logs\part_a_checks_log.txt
.venv\Scripts\python -m pytest tests -q >> logs\part_a_checks_log.txt 2>&1
type logs\part_a_checks_log.txt
echo.
echo Finished. You can close this window.
pause
