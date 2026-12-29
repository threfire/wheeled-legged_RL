@echo off
setlocal
set "DEPLOY=%~dp0..\windows_mujoco_deployment"
set "MODEL=%~dp0..\checkpoints\holepassleg_v3\hpv3-full-flat-500.onnx"
if not exist "%MODEL%" (
    echo Missing ONNX: "%MODEL%"
    exit /b 1
)
echo Holepass V3 full vehicle - flat 500 - ONNX
echo Press 3 for RL in the keyboard window. Press X there to quit teleop.
if /i not "%~1"=="--headless-smoke" start "V3 500 - Keyboard" "%ComSpec%" /d /c call "%DEPLOY%\run_windows_keyboard.bat"
call "%DEPLOY%\run_windows_mujoco.bat" --policy-backend onnx --onnx-model "%MODEL%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
exit /b %RC%
