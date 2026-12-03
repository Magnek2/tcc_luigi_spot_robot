@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 (
        echo Instale o Python 3.13 com o launcher py e tente novamente.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
set "resultado=%errorlevel%"
if "%resultado%"=="0" echo Instalacao concluida. Abra INICIAR_ROBO.bat.
pause
exit /b %resultado%
