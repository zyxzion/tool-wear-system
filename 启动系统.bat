@echo off
rem Local deployment config (contains DB credentials) is NOT tracked by Git.
setlocal
cd /d "%~dp0"

rem Start portable MySQL (no admin privilege required)
start "" /min "C:\Users\z1887\mysql-8.0.28\bin\mysqld.exe" --defaults-file="C:\Users\z1887\mysql-8.0.28\my.ini" --console
timeout /t 8 /nobreak >nul

rem Load local env (DATABASE_URL / SEED_* / SECRET_KEY) if present
if exist "%~dp0backend\deploy.local.bat" (
  call "%~dp0backend\deploy.local.bat"
) else (
  echo [INFO] backend\deploy.local.bat not found.
  echo [INFO] Copy backend\deploy.local.bat.example and fill in local credentials.
)
if "%DATABASE_URL%"=="" echo [INFO] DATABASE_URL not set, falling back to SQLite data\tool_wear.db

cd /d "%~dp0backend"
C:\Users\z1887\miniconda3\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
endlocal
