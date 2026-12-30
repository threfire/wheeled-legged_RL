@echo off
setlocal
echo USB HIL requires the updated policy-usb image. S1 centered. S0 MID, wait for READY, then S0 UP.
call "%~dp0run_v3_frame_3000.bat" --usb-port auto --board-rc %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if "%~1"=="" pause
exit /b %RC%
