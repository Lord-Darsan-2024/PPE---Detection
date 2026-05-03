#!/bin/bash

echo "=== PPE Detection System - Triton Startup ==="
echo ""
echo "Starting Triton ONNX Server + FastAPI Backend..."
echo ""

# Check if docker is running
if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker is not installed or not in PATH."
    exit 1
fi

# Start docker-compose
docker-compose up --build

echo ""
echo "=== Startup Complete ==="
echo "Application: http://localhost:8002"
echo "Triton HTTP: http://localhost:8000"
echo "Triton gRPC: localhost:8001"
