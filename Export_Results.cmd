@echo off
setlocal
if not defined RV_PYTHON set "RV_PYTHON=python"
pushd "%~dp0"
"%RV_PYTHON%" -m kineticworld export %*
set "CODE=%ERRORLEVEL%"
popd
exit /b %CODE%
