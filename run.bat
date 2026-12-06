@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.13 cv_playground.py %*
) else (
    python cv_playground.py %*
)
if errorlevel 1 pause
