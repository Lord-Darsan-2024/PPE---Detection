from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
PT_PATH = ROOT_DIR / "model" / "best.pt"
MODEL_DIR = ROOT_DIR / "triton" / "model_repository" / "ppe_model" / "1"
TARGET_ONNX = MODEL_DIR / "model.onnx"


def export_yolov8_to_onnx() -> Path:
    if not PT_PATH.exists():
        raise FileNotFoundError(f"Training weights not found: {PT_PATH}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(PT_PATH))
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=640,
            dynamic=True,
            simplify=False,
            opset=12,
            half=False,
            verbose=False,
        )
    )

    if exported_path.is_dir():
        candidates = sorted(exported_path.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError("Ultralytics export did not produce an ONNX file.")
        exported_path = candidates[0]

    shutil.copy2(exported_path, TARGET_ONNX)
    return TARGET_ONNX


if __name__ == "__main__":
    output_path = export_yolov8_to_onnx()
    print(f"Exported ONNX model to {output_path}")
