@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
call C:\ProgramData\Anaconda3\Scripts\activate.bat mujoco
if errorlevel 1 exit /b 1
python "%SCRIPT_DIR%keyboard_teleop.py" ^
  --params-file "%SCRIPT_DIR%config\keyboard_teleop_params.yaml" ^
  --height-rate-in-continuous-mode 0.15 ^
  --min-height 0.18 --max-height 0.42 %*
exit /b %errorlevel%
