from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"


def ensure_upload_dir() -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOAD_DIR


def build_file_name(prefix: str, original_name: str) -> str:
    suffix = Path(original_name).suffix.lower()
    token = uuid.uuid4().hex
    return f"{prefix}_{token}{suffix or '.jpg'}"


def save_uploaded_file(file_bytes: bytes, file_name: str, prefix: str = "upload") -> Path:
    ensure_upload_dir()
    target_path = UPLOAD_DIR / build_file_name(prefix, file_name)
    target_path.write_bytes(file_bytes)
    return target_path


def save_annotated_image(image, prefix: str = "result") -> Path:
    ensure_upload_dir()
    target_path = UPLOAD_DIR / f"{prefix}_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(target_path), image)
    return target_path


def relative_upload_url(path: Path) -> str:
    return f"/uploads/{path.name}"


def normalize_score(score: float) -> int:
    return max(0, min(100, int(round(score))))
