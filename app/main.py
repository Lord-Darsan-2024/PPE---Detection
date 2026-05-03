from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.model import analyze_image
from app.utils import ensure_upload_dir, relative_upload_url, save_annotated_image, save_uploaded_file

logger = logging.getLogger(__name__)

app = FastAPI(title="PPE Detection System", version="1.0.0")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = ensure_upload_dir()

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


@app.on_event("startup")
async def startup_event() -> None:
    ensure_upload_dir()
    logger.info("PPE Detection System startup complete")


@app.get("/health")
async def health_check() -> JSONResponse:
    """Health check endpoint for system validation."""
    try:
        from app.model import get_client
        client = get_client()
        client._ensure_session()
        logger.info("Health check passed - ONNX model is ready")
        return JSONResponse({
            "status": "healthy",
            "message": "PPE Detection System is operational",
            "model": "ONNX Runtime (local inference)",
            "version": "1.0.0"
        })
    except Exception as exc:
        logger.error(f"Health check failed: {exc}")
        return JSONResponse(
            {
                "status": "unhealthy",
                "message": f"System health check failed: {exc}",
                "error": str(exc)
            },
            status_code=503
        )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html")


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> JSONResponse:
    if not image.content_type or not image.content_type.startswith("image/"):
        logger.warning(f"Invalid file type uploaded: {image.content_type}")
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    file_bytes = await image.read()
    if not file_bytes:
        logger.warning("Empty file uploaded")
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    logger.info(f"Processing image: {image.filename} ({len(file_bytes)} bytes)")
    saved_upload = save_uploaded_file(file_bytes, image.filename or "upload.jpg", prefix="input")

    try:
        inference_result = await run_in_threadpool(analyze_image, str(saved_upload))
    except RuntimeError as exc:
        logger.error(f"Runtime error during inference: {exc}")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.error(f"File not found: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        logger.error(f"Invalid input: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    annotated_path = await run_in_threadpool(save_annotated_image, inference_result["annotated_image"], "processed")

    payload: Dict[str, Any] = {
        "total_persons": int(inference_result["total_persons"]),
        "with_helmet": int(inference_result["with_helmet"]),
        "without_helmet": int(inference_result["without_helmet"]),
        "compliance_score": float(inference_result["compliance_score"]),
        "image_url": relative_upload_url(annotated_path),
        "uploaded_image_url": relative_upload_url(saved_upload),
        "report": inference_result["report"],
    }

    logger.info(f"Prediction result: {payload['total_persons']} persons, compliance: {payload['compliance_score']}%")
    return JSONResponse(payload)
