@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 goto python
py -3 -I studio_start.py %*
exit /b %errorlevel%
:python
where python >nul 2>&1
if errorlevel 1 (
    echo PEDOT Studio requires Python 3.11 or later with venv and pip. 1>&2
    exit /b 1
)
python -I studio_start.py %*
exit /b %errorlevel%
