@echo off
setlocal
title Sunrise Hospital RAG Assistant
rem ------------------------------------------------------------------
rem  One-click launcher. Double-click this file to start the app.
rem  First run: creates .venv with Python 3.12 and installs packages.
rem ------------------------------------------------------------------

rem Always work from the folder this file is in
cd /d "%~dp0"

set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%/"
set "PY=.venv\Scripts\python.exe"

rem ---- 1. If the app is already running, just open the browser ----
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul
if not errorlevel 1 (
    echo The app is already running on port %PORT%. Opening the browser...
    start "" "%URL%"
    timeout /t 3 >nul
    exit /b 0
)

rem ---- 2. Make sure the virtual environment works ----
if exist "%PY%" (
    "%PY%" --version >nul 2>&1
    if errorlevel 1 (
        echo The .venv folder is broken ^(probably copied from another computer^). Rebuilding it...
        rmdir /s /q .venv
    )
)

if not exist "%PY%" (
    echo.
    echo === First-time setup: this takes several minutes ===
    echo.
    py -3.12 --version >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python 3.12 was not found.
        echo Install it from https://www.python.org/downloads/release/python-31210/
        echo and tick "Add python.exe to PATH" and "py launcher" during setup.
        goto :fail
    )
    py -3.12 -m venv .venv || goto :fail
    "%PY%" -m pip install --upgrade pip || goto :fail
    "%PY%" -m pip install -r requirements.txt || goto :fail
    "%PY%" -m spacy download en_core_web_sm || goto :fail
    echo.
    echo === Setup finished ===
    echo.
)

rem ---- 3. Make sure .env exists ----
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo A new .env file was created. Fill in GEMINI_API_KEY, ADMIN_USERNAME and
    echo ADMIN_PASSWORD in the Notepad window, save it, close Notepad, and the app will start.
    notepad ".env"
)

rem ---- 4. Open the browser as soon as the server answers ----
start "" /min powershell -NoProfile -WindowStyle Hidden -Command ^
  "for($i=0;$i -lt 180;$i++){try{$c=New-Object Net.Sockets.TcpClient('127.0.0.1',%PORT%);$c.Close();Start-Process '%URL%';break}catch{Start-Sleep 1}}"

rem ---- 5. Start the server (keep this window open) ----
echo.
echo Starting the server... the browser opens automatically when it is ready
echo (the first start can take up to a minute while the AI models load).
echo.
echo   Address : %URL%
echo   To stop : press Ctrl+C in this window, or just close it.
echo.
"%PY%" -m uvicorn main:app --host 127.0.0.1 --port %PORT%

echo.
echo The server has stopped.
pause
exit /b 0

:fail
echo.
echo Setup failed. Read the error above, fix it, then double-click run.bat again.
echo See the Troubleshooting section in README.md.
pause
exit /b 1
