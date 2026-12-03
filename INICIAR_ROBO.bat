@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m runner %*
) else if exist "..\tcc\Scripts\python.exe" (
    "..\tcc\Scripts\python.exe" -m runner %*
) else (
    echo Execute INSTALAR_DEPENDENCIAS.bat antes de iniciar.
    pause
    exit /b 1
)
set "resultado=%errorlevel%"
if not "%resultado%"=="0" pause
exit /b %resultado%
