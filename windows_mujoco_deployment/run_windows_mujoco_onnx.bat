@echo off
setlocal
call "%~dp0run_windows_mujoco.bat" --policy-backend onnx %*
exit /b %errorlevel%
