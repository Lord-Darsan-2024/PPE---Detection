# PPE Detection System

A production-ready PPE helmet detection web app built with FastAPI, ONNX Runtime, and a lightweight HTML/CSS dashboard.

## What it does

- Upload an image of a worksite scene
- Detect people and estimate helmet compliance
- Return a processed image with overlays
- Show summary metrics and a plain-language report
- Run locally on CPU or inside Docker

## Key Features

- FastAPI backend with clean REST endpoints
- ONNX Runtime inference on CPU
- Responsive frontend with drag-and-drop upload
- Automatic image annotation and result reporting
- Validation script for quick health checks
- Docker image for reproducible deployment
- No GPU required

## Live Endpoints

- `GET /` - Web dashboard
- `GET /health` - Health check
- `POST /predict` - Image inference
- `GET /docs` - Swagger UI

## Project Structure

```text
project/
├── app/
│   ├── main.py
│   ├── model.py
│   ├── utils.py
│   ├── static/
│   ├── templates/
│   └── uploads/
├── model/
├── triton/
├── Dockerfile
├── requirements.txt
├── validate_system.py
└── README.md
```

## Local Setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate it

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open:

```text
http://localhost:8000
```

## Docker Run

### Build

```bash
docker build -t darsan267/ppe-detection:latest .
```

### Run

```bash
docker run -p 8000:8000 darsan267/ppe-detection:latest
```

## Validation

Run the included validation script:

```bash
python validate_system.py
```

Expected result:

- Model loading passes
- Preprocessing passes
- Inference passes
- CPU compatibility passes
- API endpoints pass
- Error handling passes

## API Response

`POST /predict` returns:

```json
{
  "total_persons": 1,
  "with_helmet": 0,
  "without_helmet": 1,
  "compliance_score": 0.0,
  "image_url": "/uploads/processed_xxx.jpg",
  "uploaded_image_url": "/uploads/input_xxx.jpg",
  "report": "High risk: only 0 of 1 detected persons are wearing helmets. Immediate corrective action is recommended before work continues."
}
```

## Reliability Notes

- Uses CPU-only ONNX Runtime for portability
- Uses letterbox preprocessing to preserve image aspect ratio
- Uses threadpool execution to avoid blocking the FastAPI event loop
- Includes health checks and clear error responses

## DockerHub

Published image:

```text
darsan267/ppe-detection:latest
```

## Submission Summary

This project is ready for academic submission and demo use:

- GitHub repository initialized and pushed
- DockerHub image pushed successfully
- Backend and frontend verified locally
- Validation script passes all checks
- No GPU required

## Troubleshooting

### Server does not start

- Ensure dependencies are installed
- Confirm you are in the correct virtual environment
- Check port `8000` is free

### No detections shown

- Use a clearer, closer image
- Make sure the subject is visible and well lit
- Try a different sample image with a visible person

### Docker build is slow

- Make sure `.dockerignore` is present
- Avoid including `.venv`, `venv`, and generated uploads in the build context

## License

No license has been added yet. Add one if you want to publish this publicly.
