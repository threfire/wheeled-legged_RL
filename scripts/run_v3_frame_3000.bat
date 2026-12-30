@echo off
setlocal
set "DEPLOY=%~dp0..\windows_mujoco_deployment"
set "MODEL=%~dp0..\checkpoints\holepassleg_v3\hpv3-frame-flat-3000.onnx"
set "CPOLICY=%~dp0..\c\chassis\algorithm"
echo Holepass V3 bare frame - checkpoint 3000 - 10.75 kg
for %%A in (%*) do (
    if /i "%%~A"=="--board-rc" goto run
    if /i "%%~A"=="--headless-smoke" goto run
    if /i "%%~A"=="--viewer-smoke" goto run
    if /i "%%~A"=="--help" goto run
)
echo Press 2 for PREPARE, wait for READY, then press 3 for RL. Press 0 for IDLE or X to quit.
start "V3 frame 3000 - Keyboard" "%ComSpec%" /d /c call "%DEPLOY%\run_windows_keyboard.bat" --deploy-live
:run
call "%DEPLOY%\run_windows_mujoco.bat" --deploy-live --bare-frame 10.75 --policy-backend c --onnx-model "%MODEL%" --c-policy-dir "%CPOLICY%" %*
exit /b %errorlevel%
