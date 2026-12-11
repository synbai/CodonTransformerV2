@echo off
setlocal
pushd "%~dp0"
if not defined CT2_STUDIO_ROOT set "CT2_STUDIO_ROOT=%USERPROFILE%\ct2-robot"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -u app.py --open-browser %*
  goto :finished
)
if exist "%CT2_STUDIO_ROOT%\.venv-ct2-studio\Scripts\python.exe" (
  "%CT2_STUDIO_ROOT%\.venv-ct2-studio\Scripts\python.exe" -B -u app.py --open-browser %*
  goto :finished
)
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -B -u app.py --open-browser %*
  goto :finished
)
where python >nul 2>nul
if not errorlevel 1 (
  python -B -u app.py --open-browser %*
  goto :finished
)
echo Python 3.10 or newer is required. Install Python and run this launcher again.
popd
pause
exit /b 1

:finished
set "ct2_exit=%ERRORLEVEL%"
popd
if not "%ct2_exit%"=="0" pause
exit /b %ct2_exit%