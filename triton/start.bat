@echo off
setlocal enabledelayedexpansion

echo.
echo === PPE Detection System - Triton Startup ===
echo.
echo Starting Triton ONNX Server + FastAPI Backend...
echo.

REM Check if docker is running
docker ps >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker is not running or not installed.
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

REM Start docker-compose
docker-compose up --build

echo.
echo === Startup Complete ===
echo Application: http://localhost:8002
echo Triton HTTP: http://localhost:8000
echo Triton gRPC: localhost:8001
echo.
pause
