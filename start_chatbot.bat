@echo off
rem Start the chatbot web app (lesson 6). The browser opens automatically. Press Ctrl+C or close this window to stop.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo .venv not found. Follow the install steps in README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" chatbot\api.py %*
pause
