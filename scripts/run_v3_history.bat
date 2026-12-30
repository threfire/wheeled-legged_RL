@echo off
setlocal
set "DEPLOY=%~dp0..\windows_mujoco_deployment"
if not defined V3_HISTORY_POLICY_DIR set "V3_HISTORY_POLICY_DIR=%~dp0..\checkpoints\holepassleg_v3\history"
for %%A in (%*) do (
    if /i "%%~A"=="--headless-smoke" goto run
    if /i "%%~A"=="--viewer-smoke" goto run
    if /i "%%~A"=="--help" goto run
    if /i "%%~A"=="--board-rc" goto run
)
if not exist "%V3_HISTORY_POLICY_DIR%\policy.onnx" (
    echo Export V3-History first: python scripts\export_holepassleg_v3_history.py --checkpoint PATH
    exit /b 1
)
echo V3-History - Press 3 for RL in the keyboard window. Press X there to quit.
start "V3-History - Keyboard" "%ComSpec%" /d /c call "%DEPLOY%\run_windows_keyboard.bat"
:run
call "%DEPLOY%\run_windows_mujoco.bat" --policy-backend c --c-policy-dir "%V3_HISTORY_POLICY_DIR%" --onnx-model "%V3_HISTORY_POLICY_DIR%\policy.onnx" %*
exit /b %ERRORLEVEL%
