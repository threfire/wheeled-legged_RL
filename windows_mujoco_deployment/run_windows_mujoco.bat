@echo off
setlocal
call C:\ProgramData\Anaconda3\Scripts\activate.bat mujoco
if errorlevel 1 exit /b 1
if exist C:\msys64\ucrt64\bin\gcc.exe set "PATH=C:\msys64\ucrt64\bin;%PATH%"
python "%~dp0run_windows_mujoco.py" %*
