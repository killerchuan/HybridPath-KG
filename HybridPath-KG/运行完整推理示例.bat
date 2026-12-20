@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "BUNDLED=C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1216-1161-0_26.1216.1161.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
if exist "%BUNDLED%" (
  set "PYEXE=%BUNDLED%"
) else (
  set "PYEXE=python"
)

"%PYEXE%" -m hybridpath.cli example S04-TE01 --method full
echo.
pause
