@echo off
setlocal
call "%~dp0run_v3_frame_500.bat" --usb-port auto --board-rc %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
exit /b %RC%
