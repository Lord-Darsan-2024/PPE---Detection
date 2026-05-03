# Triton PPE Detection System

Lightweight, CPU-based NVIDIA Triton Inference Server setup for YOLOv8 PPE detection.

## Quick Start

### Prerequisites

- Docker and Docker Compose installed
- ~2GB disk space
- CPU with at least 2 cores

### Launch (recommended dev flow)

There are two ways to run the stack:

1) Quick: run only Triton in Docker and run the FastAPI app locally (fastest, avoids rebuilding the app image)

```bash
cd triton
docker-compose -f docker-compose.triton-only.yml up --build
```

Wait for Triton to show it is ready, then in a separate terminal run the app locally from the project root (see below).

2) Full compose (builds both Triton and app)

```bash
cd triton
docker-compose up --build
```

### Access

- **Application**: http://localhost:8002
- **Triton Server**: http://localhost:8000 (HTTP)
- **Triton gRPC**: localhost:8001

### Workflow

1. Open http://localhost:8002 in browser
2. Upload an image (JPG, PNG, WEBP)
3. View:
   - Detection boxes with confidence scores
   - Person counts (total, with helmet, without helmet)
   - Compliance score (%)
   - Safety report

## Architecture

- **Triton Service**: `lucasblue/tritonserver-onnx:24.04-cpu` (~500MB)
- **Model Format**: ONNX (YOLOv8)
- **Backend**: FastAPI + OpenCV
- **Input**: 640×640 RGB images
- **Output**: Bounding boxes, class IDs, confidence scores

## Configuration

### Model Config (config.pbtxt)

- **Platform**: onnxruntime_onnx
- **Input**: images (FP32, 3×640×640)
- **Output**: output0 (FP32, flattened)
- **Batch Size**: 1
- **Runtime**: CPU

### Environment Variables (in docker-compose.yml)

- `TRITON_URL`: triton:8000
- `TRITON_CONFIDENCE_THRESHOLD`: 0.25
- `TRITON_NMS_THRESHOLD`: 0.45

## Troubleshooting

### Slow startup

The lightweight image may take 10–15 seconds to start. This is normal.

### Connection refused

Ensure Triton container is running:
```bash
docker-compose ps
```

### Out of memory

Reduce image size or run fewer requests in parallel.

## Performance

- **Model Size**: ~11.5 MB (ONNX)
- **Inference Time**: 50–100ms per image (CPU)
- **Memory**: ~200 MB
- **Total Image Size**: ~500 MB (Triton) + ~1 GB (App)

## Production Notes

- Use `restart: unless-stopped` for automatic recovery
- Mount volumes for persistent logging (optional)
- Scale Triton instances for higher throughput
- Use gRPC for better latency (8001)

## Files

- `docker-compose.yml` - Container orchestration
- `model_repository/ppe_model/config.pbtxt` - Model configuration
- `model_repository/ppe_model/1/model.onnx` - Exported YOLOv8 model
- `client/triton_client.py` - Inference client
- `export_onnx.py` - Export script (already run)

---

For more details, see the main project README.

### Running the FastAPI app locally (dev)

From the project root (not the `triton` dir):

```bash
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the UI at `http://localhost:8000` when running locally. If you used the full compose run (app in Docker), open `http://localhost:8002`.
