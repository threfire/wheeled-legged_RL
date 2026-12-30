@echo off
setlocal
set "DEPLOY=%~dp0..\windows_mujoco_deployment"
set "MODEL=%~dp0..\checkpoints\holepassleg_v3\hpv3-frame-flat-500.onnx"
set "CPOLICY=%~dp0..\checkpoints\holepassleg_v3\hpv3-frame-flat-500-c"
echo Holepass V3 bare frame - checkpoint 500 - 10.75 kg
for %%A in (%*) do (
    if /i "%%~A"=="--board-rc" goto run
    if /i "%%~A"=="--headless-smoke" goto run
    if /i "%%~A"=="--viewer-smoke" goto run
    if /i "%%~A"=="--help" goto run
)
echo Press 3 for RL in the keyboard window. Press X there to quit teleop.
start "V3 frame 500 - Keyboard" "%ComSpec%" /d /c call "%DEPLOY%\run_windows_keyboard.bat"
:run
call "%DEPLOY%\run_windows_mujoco.bat" --bare-frame 10.75 --policy-backend c --onnx-model "%MODEL%" --c-policy-dir "%CPOLICY%" %*
exit /b %errorlevel%
