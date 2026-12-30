@echo off
setlocal
set "DEPLOY=%~dp0..\windows_mujoco_deployment"
set "MODEL=%~dp0..\checkpoints\holepassleg_v3\hpv3-full-tuned-1500"
echo Holepass V3 Full Tuned - checkpoint 1500 - default: quantized C
for %%A in (%*) do (
    if /i "%%~A"=="--headless-smoke" goto run
    if /i "%%~A"=="--viewer-smoke" goto run
    if /i "%%~A"=="--help" goto run
    if /i "%%~A"=="--board-rc" goto run
)
echo Press 3 for RL in the keyboard window. Press X there to quit.
start "V3 Full Tuned 1500 - Keyboard" "%ComSpec%" /d /c call "%DEPLOY%\run_windows_keyboard.bat"
:run
call "%DEPLOY%\run_windows_mujoco.bat" --policy-backend c --c-policy-dir "%MODEL%-c" --onnx-model "%MODEL%.onnx" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
exit /b %RC%
