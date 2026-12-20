@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "BUNDLED=C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1216-1161-0_26.1216.1161.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe"
set "PYEXE=python"
if exist "%BUNDLED%" set "PYEXE=%BUNDLED%"
set "LOGDIR=%~dp0logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo.
echo ============================================================
echo   HybridPath-KG Web Console
echo   URL: http://127.0.0.1:8000
echo ============================================================
echo.

rem If the service is already running, simply open it and keep this window visible.
powershell.exe -NoProfile -WindowStyle Hidden -Command "try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; exit 0 } } catch {}; exit 1"
if not errorlevel 1 (
  echo Service is already running. Browser opened.
  echo Press any key to close this window.
  pause >nul
  exit /b 0
)

echo Starting local service. Keep this window open...
echo The browser will open automatically in about 2 seconds.
echo Press Ctrl+C to stop the service.
echo.

start "" powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:8000'"
"%PYEXE%" -m hybridpath.web --host 127.0.0.1 --port 8000 >>"%LOGDIR%\web-stdout.log" 2>>"%LOGDIR%\web-stderr.log"
set "EXITCODE=%ERRORLEVEL%"

echo.
if not "%EXITCODE%"=="0" (
  echo Service failed to start. Exit code: %EXITCODE%
  echo Error details:
  type "%LOGDIR%\web-stderr.log"
)
echo Service stopped. Press any key to close this window.
pause >nul
exit /b %EXITCODE%
