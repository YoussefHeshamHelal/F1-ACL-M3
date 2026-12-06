@echo off
REM ---------------------------------------------------------------------------
REM One-time setup on Windows: finds Python 3.11+, creates .venv in this folder,
REM installs requirements.txt and downloads the MiniLM model into models\minilm.
REM Everything is written to logs\setup_log.txt. Safe to run again.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
set "LOG=logs\setup_log.txt"
echo ==== setup started %date% %time% ==== > "%LOG%"

REM ---- find a Python 3.11 - 3.13 interpreter --------------------------------
set "PY="
for %%V in (3.12 3.13 3.11) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13)" >nul 2>&1 && set "PY=python"
)
echo --- python versions found by the launcher: >> "%LOG%"
py -0p >> "%LOG%" 2>&1
echo --- python on PATH: >> "%LOG%"
where python >> "%LOG%" 2>&1
echo --- git: >> "%LOG%"
git --version >> "%LOG%" 2>&1 || echo GIT_NOT_FOUND >> "%LOG%"

if not defined PY (
    echo NO_SUITABLE_PYTHON >> "%LOG%"
    echo.
    echo Python 3.11, 3.12 or 3.13 was not found. Details are in %LOG%.
    echo Then close this window.
    pause
    exit /b 1
)
echo --- using: %PY% >> "%LOG%"
%PY% --version >> "%LOG%" 2>&1

REM ---- virtual environment ---------------------------------------------------
echo Creating the project environment (.venv) ...
if not exist .venv\Scripts\python.exe (
    %PY% -m venv .venv >> "%LOG%" 2>&1
)
if not exist .venv\Scripts\python.exe (
    echo VENV_FAILED >> "%LOG%"
    echo Could not create .venv. Details are in %LOG%.
    pause
    exit /b 1
)

echo Installing packages (this can take several minutes) ...
.venv\Scripts\python -m pip install --upgrade pip >> "%LOG%" 2>&1
.venv\Scripts\python -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo PIP_INSTALL_FAILED >> "%LOG%"
    echo Package installation failed. Details are in %LOG%.
    pause
    exit /b 1
)

echo Installing LIME from the bundled package (its source build is broken on Windows) ...
.venv\Scripts\python -m pip install --force-reinstall --no-deps wheels\lime-0.2.0.1-py3-none-any.whl >> "%LOG%" 2>&1

echo Downloading the MiniLM model ...
.venv\Scripts\python tools\download_minilm.py >> "%LOG%" 2>&1

echo Checking the installation ...
.venv\Scripts\python -c "import sys, numpy, pandas, sklearn, shap, lime.lime_tabular, onnxruntime, tokenizers, neo4j, streamlit, groq, dotenv, unidecode; print('python', sys.version.split()[0], '| sklearn', sklearn.__version__, '| shap', shap.__version__); print('IMPORTS_OK')" >> "%LOG%" 2>&1

echo ==== setup finished %date% %time% ==== >> "%LOG%"
echo SETUP_DONE >> "%LOG%"
echo.
echo Setup finished. You can close this window.
pause
