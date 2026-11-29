@echo off
setlocal
pushd "%~dp0" || exit /b 1
start "" "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m mujoco.viewer --mjcf dogleg_floating.xml
popd
