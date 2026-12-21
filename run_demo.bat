@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONPATH=%~dp0.demo-deps"
set "PYTHONUTF8=1"
where python.exe >nul 2>&1
if errorlevel 1 (
  echo Python not found. Install Python 3.12 and add it to PATH.
  goto failed
)
python.exe -B -c "import cv2, numpy" >nul 2>&1
if errorlevel 1 (
  echo Dependencies missing. See README-live.md; offline demo.html still works.
  goto failed
)
python.exe -B "%~dp0run_live.py" %*
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
if "%~1"=="" pause
exit /b 1
