@echo off
REM Pushes the Milestone3 branch to GitHub with your own git identity as the author of every commit.
REM Output: logs\push_log.txt
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
set "LOG=logs\push_log.txt"
set "G=git -c safe.directory=* -c core.autocrlf=false"
echo ==== push started %date% %time% ==== > "%LOG%"

set "GNAME="
set "GEMAIL="
for /f "delims=" %%a in ('git config --global user.name') do set "GNAME=%%a"
for /f "delims=" %%a in ('git config --global user.email') do set "GEMAIL=%%a"
echo your git identity: %GNAME% ^<%GEMAIL%^> >> "%LOG%"
if not defined GEMAIL (
    echo NO_GIT_IDENTITY >> "%LOG%"
    echo Your git name / email is not set on this computer. Nothing was pushed.
    pause
    exit /b 1
)

echo Setting you as the author of every commit ...
%G% status --short >> "%LOG%" 2>&1
%G% rebase --root --exec "git -c 'safe.directory=*' -c core.autocrlf=false commit --amend --no-edit --reset-author" >> "%LOG%" 2>&1
if errorlevel 1 (
    %G% rebase --abort >> "%LOG%" 2>&1
    echo REBASE_FAILED >> "%LOG%"
    echo Something went wrong before pushing. Nothing was pushed. Details are in %LOG%.
    pause
    exit /b 1
)
%G% log --format="%%h  %%an <%%ae>  %%s" >> "%LOG%" 2>&1

echo Pushing to GitHub (a browser window may ask you to sign in) ...
%G% push -u origin Milestone3 >> "%LOG%" 2>&1
if errorlevel 1 (
    echo PUSH_FAILED >> "%LOG%"
    echo The push failed. Details are in %LOG%.
    pause
    exit /b 1
)
echo PUSH_OK >> "%LOG%"
echo.
echo Pushed. You can close this window.
pause
