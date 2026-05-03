from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

CLASS_NAMES = {
    0: "With Helmet",
    1: "Without Helmet",
}

CLASS_COLORS = {
    0: (46, 204, 113),
    1: (0, 165, 255),
}


@dataclass(frozen=True)
class Detection:
    box: Tuple[float, float, float, float]
    class_id: int
    score: float


@dataclass(frozen=True)
class PredictionResult:
    detections: List[Detection]
    image_shape: Tuple[int, int]


@dataclass(frozen=True)
class PreprocessMeta:
    scale: float
    pad_left: int
    pad_top: int


class OnnxPPEClient:
    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        confidence_threshold: float = 0.15,
        nms_threshold: float = 0.45,
    ) -> None:
        self.model_path = model_path
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self._session = None
        self._input_name = "images"
        self._output_name = "output0"

    @classmethod
    def from_env(cls) -> "OnnxPPEClient":
        model_path = cls._resolve_model_path()
        return cls(
            model_path=model_path,
            input_size=int(os.getenv("ONNX_INPUT_SIZE", "640")),
            confidence_threshold=float(os.getenv("ONNX_CONFIDENCE_THRESHOLD", "0.15")),
            nms_threshold=float(os.getenv("ONNX_NMS_THRESHOLD", "0.45")),
        )

    @staticmethod
    def _resolve_model_path() -> Path:
        candidates = []
        env_path = os.getenv("ONNX_MODEL_PATH")
        if env_path:
            candidates.append(Path(env_path))

        candidates.extend(
            [
                BASE_DIR / "model" / "model.onnx",
                BASE_DIR / "triton" / "model_repository" / "ppe_model" / "1" / "model.onnx",
            ]
        )

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(
            "ONNX model file not found. Set ONNX_MODEL_PATH or place model at "
            "'model/model.onnx' or 'triton/model_repository/ppe_model/1/model.onnx'."
        )

    def _ensure_session(self):
        if self._session is not None:
            return

        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - runtime dependency
            logger.error("onnxruntime not available - ONNX inference will fail")
            raise RuntimeError("onnxruntime is required for local ONNX inference.") from exc

        providers = ["CPUExecutionProvider"]
        try:
            self._session = ort.InferenceSession(str(self.model_path), providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name
            logger.info(f"ONNX model loaded successfully from {self.model_path}")
            logger.info(f"Using ONNX inference (input: {self._input_name}, output: {self._output_name})")
        except Exception as exc:
            logger.error(f"Failed to load ONNX model: {exc}")
            raise

    def predict(self, image_path: str) -> PredictionResult:
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Unable to read image at {image_path}")
            raise ValueError("Unable to read the uploaded image.")

        batch, preprocess_meta = self._preprocess(image)
        self._ensure_session()

        try:
            logger.debug(f"Running ONNX inference on {image_path}")
            output = self._session.run([self._output_name], {self._input_name: batch})[0]
            logger.debug(f"Inference successful, output shape: {output.shape}")
        except Exception as exc:  # pragma: no cover - runtime inference failure
            logger.error(f"ONNX inference failed: {exc}")
            raise RuntimeError(f"ONNX inference failed: {exc}") from exc

        detections = self._postprocess(output, image.shape[:2], preprocess_meta)
        logger.info(f"Inference complete: {len(detections)} detections found")
        return PredictionResult(detections=detections, image_shape=image.shape[:2])

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, PreprocessMeta]:
        # Use letterbox padding to preserve aspect ratio; this matches YOLO preprocessing better than direct stretching.
        src_h, src_w = image.shape[:2]
        scale = min(self.input_size / float(src_w), self.input_size / float(src_h))
        resized_w = max(1, int(round(src_w * scale)))
        resized_h = max(1, int(round(src_h * scale)))

        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_w = self.input_size - resized_w
        pad_h = self.input_size - resized_h
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top

        letterboxed = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        chw = np.transpose(normalized, (2, 0, 1))
        batch = np.expand_dims(chw, axis=0)
        return batch, PreprocessMeta(scale=scale, pad_left=pad_left, pad_top=pad_top)

    def _postprocess(
        self,
        output: np.ndarray,
        image_shape: Tuple[int, int],
        preprocess_meta: PreprocessMeta,
    ) -> List[Detection]:
        prediction = np.asarray(output)
        if prediction.ndim == 3:
            prediction = prediction[0]
        if prediction.ndim != 2:
            raise ValueError(f"Unexpected ONNX output shape: {prediction.shape}")

        if prediction.shape[0] < prediction.shape[1]:
            candidate_map = prediction
        else:
            candidate_map = prediction.T

        if candidate_map.shape[0] < 5:
            raise ValueError(f"Unexpected ONNX output shape: {candidate_map.shape}")

        boxes_xywh = candidate_map[:4].T
        class_scores = candidate_map[4:].T
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        keep_mask = confidences >= self.confidence_threshold
        boxes_xywh = boxes_xywh[keep_mask]
        class_ids = class_ids[keep_mask]
        confidences = confidences[keep_mask]

        if boxes_xywh.size == 0:
            return []

        boxes_xyxy = self._xywh_to_xyxy(boxes_xywh)

        # Undo letterbox transform (remove pad, then divide by scale) and clip to original image bounds.
        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - preprocess_meta.pad_left) / max(preprocess_meta.scale, 1e-6)
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - preprocess_meta.pad_top) / max(preprocess_meta.scale, 1e-6)
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, image_shape[1] - 1)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, image_shape[0] - 1)

        keep_indices = self._class_aware_nms(boxes_xyxy, confidences, class_ids)
        detections = [
            Detection(
                box=tuple(float(value) for value in boxes_xyxy[index].tolist()),
                class_id=int(class_ids[index]),
                score=float(confidences[index]),
            )
            for index in keep_indices
        ]
        detections.sort(key=lambda detection: detection.score, reverse=True)
        return detections

    @staticmethod
    def _xywh_to_xyxy(boxes_xywh: np.ndarray) -> np.ndarray:
        boxes_xyxy = np.empty_like(boxes_xywh, dtype=np.float32)
        boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0
        return boxes_xyxy

    def _class_aware_nms(self, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> List[int]:
        keep: List[int] = []
        for class_id in np.unique(class_ids):
            class_indices = np.where(class_ids == class_id)[0]
            sorted_indices = class_indices[np.argsort(scores[class_indices])[::-1]]

            while sorted_indices.size > 0:
                current = int(sorted_indices[0])
                keep.append(current)
                if sorted_indices.size == 1:
                    break

                remaining = sorted_indices[1:]
                overlaps = self._iou(boxes[current], boxes[remaining])
                sorted_indices = remaining[overlaps <= self.nms_threshold]

        return keep

    @staticmethod
    def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        if boxes.size == 0:
            return np.array([], dtype=np.float32)

        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection_width = np.maximum(0.0, x2 - x1)
        intersection_height = np.maximum(0.0, y2 - y1)
        intersection_area = intersection_width * intersection_height

        box_area = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
        boxes_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        union = box_area + boxes_area - intersection_area
        union = np.maximum(union, 1e-6)
        return intersection_area / union


@lru_cache(maxsize=1)
def get_client() -> OnnxPPEClient:
    return OnnxPPEClient.from_env()


def _draw_boxes(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
    annotated = image.copy()

    for detection in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in detection.box]
        class_id = detection.class_id
        label = CLASS_NAMES.get(class_id, f"Class {class_id}")
        color = CLASS_COLORS.get(class_id, (255, 255, 255))
        caption = f"{label} {detection.score:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (text_width, text_height), baseline = cv2.getTextSize(
            caption,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1,
        )
        top = max(y1 - text_height - baseline - 6, 0)
        cv2.rectangle(
            annotated,
            (x1, top),
            (x1 + text_width + 8, top + text_height + baseline + 6),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            caption,
            (x1 + 4, top + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def generate_report(total_persons: int, with_helmet: int, without_helmet: int, compliance_score: float) -> str:
    if total_persons == 0:
        return (
            "No people were detected in the image. The scene appears clear, but the system "
            "could not evaluate helmet compliance because there were no person detections."
        )

    if compliance_score > 80:
        return (
            f"Safe: {with_helmet} of {total_persons} detected persons are wearing helmets. "
            "The scene is largely compliant. Keep reinforcing PPE discipline and perform routine checks."
        )
    if compliance_score >= 50:
        return (
            f"Moderate risk: helmet usage is mixed, with {with_helmet} compliant detections and "
            f"{without_helmet} non-compliant detections. Increase supervision and remind workers to wear helmets consistently."
        )
    return (
        f"High risk: only {with_helmet} of {total_persons} detected persons are wearing helmets. "
        "Immediate corrective action is recommended before work continues."
    )


def analyze_image(image_path: str) -> Dict[str, object]:
    logger.info(f"Starting analysis on image: {image_path}")
    client = get_client()
    prediction: PredictionResult = client.predict(image_path)

    source_image = cv2.imread(image_path)
    if source_image is None:
        logger.error(f"Unable to read image at {image_path}")
        raise ValueError("Unable to read the uploaded image.")

    annotated_image = _draw_boxes(source_image, prediction.detections)
    total_persons = len(prediction.detections)
    with_helmet = sum(1 for detection in prediction.detections if detection.class_id == 0)
    without_helmet = sum(1 for detection in prediction.detections if detection.class_id == 1)
    compliance_score = round((with_helmet / total_persons) * 100, 2) if total_persons else 0.0
    report = generate_report(total_persons, with_helmet, without_helmet, compliance_score)

    logger.info(
        f"Analysis complete: {total_persons} persons, {with_helmet} with helmet, "
        f"{without_helmet} without helmet, compliance: {compliance_score}%"
    )

    return {
        "annotated_image": annotated_image,
        "total_persons": total_persons,
        "with_helmet": with_helmet,
        "without_helmet": without_helmet,
        "compliance_score": compliance_score,
        "report": report,
    }
