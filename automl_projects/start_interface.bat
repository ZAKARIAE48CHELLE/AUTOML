@echo off
cd /d "%~dp0"
echo Starting the AutoML lab with Docker...
docker compose up -d --build
if errorlevel 1 (
  echo.
  echo The lab could not start. Check that Docker Desktop is running.
  pause
  exit /b 1
)
echo Open http://localhost:8600
start http://localhost:8600
