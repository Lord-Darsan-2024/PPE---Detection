from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    box: Tuple[float, float, float, float]
    class_id: int
    score: float


@dataclass(frozen=True)
class PredictionResult:
    detections: List[Detection]
    image_shape: Tuple[int, int]


@lru_cache(maxsize=1)
def _load_triton_http_modules():
    try:
        from tritonclient.http import InferInput, InferRequestedOutput, InferenceServerClient
    except ImportError as exc:  # pragma: no cover - runtime dependency in container
        raise RuntimeError(
            "tritonclient[http] is required for Triton inference. Install it in the runtime image."
        ) from exc

    return InferenceServerClient, InferInput, InferRequestedOutput


class TritonPPEClient:
    def __init__(
        self,
        url: str,
        model_name: str = "ppe_model",
        input_name: str = "images",
        output_name: str = "output0",
        input_size: int = 640,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        timeout: float = 30.0,
    ) -> None:
        self.url = url
        self.model_name = model_name
        self.input_name = input_name
        self.output_name = output_name
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.timeout = timeout
        self._client = None

    @classmethod
    def from_env(cls) -> "TritonPPEClient":
        return cls(
            url=os.getenv("TRITON_URL", "localhost:8000"),
            model_name=os.getenv("TRITON_MODEL_NAME", "ppe_model"),
            input_name=os.getenv("TRITON_INPUT_NAME", "images"),
            output_name=os.getenv("TRITON_OUTPUT_NAME", "output0"),
            input_size=int(os.getenv("TRITON_INPUT_SIZE", "640")),
            confidence_threshold=float(os.getenv("TRITON_CONFIDENCE_THRESHOLD", "0.25")),
            nms_threshold=float(os.getenv("TRITON_NMS_THRESHOLD", "0.45")),
            timeout=float(os.getenv("TRITON_TIMEOUT", "30")),
        )

    def _get_client(self):
        if self._client is None:
            inference_client, _, _ = _load_triton_http_modules()
            self._client = inference_client(url=self.url, verbose=False)
        return self._client

    def predict(self, image_path: str) -> PredictionResult:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Unable to read the uploaded image.")

        batch = self._preprocess(image)
        client = self._get_client()
        infer_input_cls = _load_triton_http_modules()[1]
        requested_output_cls = _load_triton_http_modules()[2]

        infer_input = infer_input_cls(self.input_name, batch.shape, "FP32")
        infer_input.set_data_from_numpy(batch)
        requested_output = requested_output_cls(self.output_name)

        try:
            response = client.infer(
                model_name=self.model_name,
                inputs=[infer_input],
                outputs=[requested_output],
            )
        except Exception as exc:  # pragma: no cover - network/runtime failure
            raise RuntimeError(f"Triton inference failed: {exc}") from exc

        raw_output = response.as_numpy(self.output_name)
        detections = self._postprocess(raw_output, image.shape[:2])
        return PredictionResult(detections=detections, image_shape=image.shape[:2])

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def _postprocess(self, output: np.ndarray, image_shape: Tuple[int, int]) -> List[Detection]:
        if output is None:
            return []

        prediction = np.asarray(output)
        if prediction.ndim == 3:
            prediction = prediction[0]
        if prediction.ndim != 2:
            raise ValueError(f"Unexpected Triton output shape: {prediction.shape}")

        if prediction.shape[0] < prediction.shape[1]:
            candidate_map = prediction
        else:
            candidate_map = prediction.T

        if candidate_map.shape[0] < 5:
            raise ValueError(f"Unexpected Triton output shape: {candidate_map.shape}")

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
        scale_x = image_shape[1] / float(self.input_size)
        scale_y = image_shape[0] / float(self.input_size)
        boxes_xyxy[:, [0, 2]] *= scale_x
        boxes_xyxy[:, [1, 3]] *= scale_y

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
