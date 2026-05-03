# Release Notes

## PPE Detection System - Submission Release

### What is included
- FastAPI web application for PPE helmet detection
- ONNX Runtime CPU inference pipeline
- Dockerized deployment setup
- Responsive HTML/CSS dashboard
- Validation script for local testing
- GitHub-ready repository structure

### Verified functionality
- Backend API runs on `/`, `/health`, and `/predict`
- Frontend dashboard loads successfully
- Local ONNX inference works on CPU
- Docker image builds and runs
- DockerHub image pushed successfully
- GitHub repository initialized and pushed

### Notes for submission
- Use Python 3.13 with `numpy>=2.0.0`
- No GPU is required
- The repo is ready for cloning, running, and containerized deployment

### Quick start
```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker run
```bash
docker run -p 8000:8000 darsan267/ppe-detection:latest
```
