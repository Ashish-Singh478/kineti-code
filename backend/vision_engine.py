"""Object tracking from short physics videos."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


logger = logging.getLogger(__name__)


class VisionTracker:
    """Track an object in a video and return its pixel-coordinate trajectory."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        target_class: int | None = 32,
        conf: float = 0.25,
    ) -> None:
        if target_class is not None and target_class < 0:
            raise ValueError("target_class must be non-negative or None.")
        if not 0 < conf <= 1:
            raise ValueError("conf must be greater than 0 and at most 1.")

        backend_dir = Path(__file__).resolve().parent
        self.model_path = (
            backend_dir / "models" / "yolov8n.pt"
            if model_path is None
            else Path(model_path)
        )
        if not self.model_path.is_absolute():
            self.model_path = backend_dir / self.model_path
        self.target_class = target_class
        self.conf = conf
        self.model = YOLO(str(self.model_path))
        self.fps: float = 30.0
        self.frame_size: tuple[int, int] = (0, 0)

    @staticmethod
    def _detections(result: Any) -> list[dict[str, float | int]]:
        """Convert one Ultralytics result into simple center-point records."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        detections: list[dict[str, float | int]] = []
        for box, confidence, class_id in zip(coordinates, confidences, classes):
            x1, y1, x2, y2 = (float(value) for value in box)
            detections.append(
                {
                    "x": (x1 + x2) / 2.0,
                    "y": (y1 + y2) / 2.0,
                    "confidence": float(confidence),
                    "class_id": int(class_id),
                }
            )
        return detections

    @staticmethod
    def _choose_track(
        frame_detections: list[list[dict[str, float | int]]],
        class_id: int | None,
    ) -> list[tuple[int, float, float]]:
        """Greedily follow one class, preferring continuity between frames."""
        previous: tuple[float, float] | None = None
        selected: list[tuple[int, float, float]] = []
        for frame_index, detections in enumerate(frame_detections):
            candidates = (
                detections
                if class_id is None
                else [item for item in detections if item["class_id"] == class_id]
            )
            if not candidates:
                continue
            if previous is None:
                chosen = max(candidates, key=lambda item: float(item["confidence"]))
            else:
                chosen = min(
                    candidates,
                    key=lambda item: (
                        (float(item["x"]) - previous[0]) ** 2
                        + (float(item["y"]) - previous[1]) ** 2
                    ),
                )
            x, y = float(chosen["x"]), float(chosen["y"])
            selected.append((frame_index, x, y))
            previous = (x, y)
        return selected

    @classmethod
    def _fallback_track(
        cls, frame_detections: list[list[dict[str, float | int]]]
    ) -> list[tuple[int, float, float]]:
        """Choose the candidate object trajectory with greatest displacement."""
        class_ids = {
            int(item["class_id"])
            for detections in frame_detections
            for item in detections
        }
        tracks: list[list[tuple[int, float, float]]] = []
        for class_id in class_ids:
            first_frame = next(
                (
                    frame_index
                    for frame_index, detections in enumerate(frame_detections)
                    if any(item["class_id"] == class_id for item in detections)
                ),
                None,
            )
            if first_frame is None:
                continue
            seeds = [
                item
                for item in frame_detections[first_frame]
                if item["class_id"] == class_id
            ]
            for seed in seeds:
                previous = (float(seed["x"]), float(seed["y"]))
                track = [(first_frame, previous[0], previous[1])]
                for frame_index in range(first_frame + 1, len(frame_detections)):
                    candidates = [
                        item
                        for item in frame_detections[frame_index]
                        if item["class_id"] == class_id
                    ]
                    if not candidates:
                        continue
                    chosen = min(
                        candidates,
                        key=lambda item: (
                            (float(item["x"]) - previous[0]) ** 2
                            + (float(item["y"]) - previous[1]) ** 2
                        ),
                    )
                    previous = (float(chosen["x"]), float(chosen["y"]))
                    track.append((frame_index, previous[0], previous[1]))
                tracks.append(track)
        tracks = [track for track in tracks if len(track) >= 2]
        if not tracks:
            return []
        return max(
            tracks,
            key=lambda track: sum(
                float(np.hypot(x2 - x1, y2 - y1))
                for (_, x1, y1), (_, x2, y2) in zip(track, track[1:])
            ),
        )

    @staticmethod
    def _interpolate(
        track: list[tuple[int, float, float]], fps: float, max_gap: int
    ) -> list[dict[str, float | int]]:
        """Fill short internal detection gaps and reject long gaps."""
        if not track:
            return []
        interpolated: list[dict[str, float | int]] = []
        for index, (frame_index, x, y) in enumerate(track):
            interpolated.append(
                {"time_sec": frame_index / fps, "x": int(round(x)), "y": int(round(y))}
            )
            if index + 1 >= len(track):
                continue
            next_frame, next_x, next_y = track[index + 1]
            gap = next_frame - frame_index - 1
            if gap > max_gap:
                raise ValueError(
                    f"Tracking gap of {gap} frames exceeds the maximum of {max_gap}."
                )
            if gap > 0:
                values_x = np.linspace(x, next_x, gap + 2)[1:-1]
                values_y = np.linspace(y, next_y, gap + 2)[1:-1]
                for offset, (fill_x, fill_y) in enumerate(zip(values_x, values_y), 1):
                    interpolated.append(
                        {
                            "time_sec": (frame_index + offset) / fps,
                            "x": int(round(float(fill_x))),
                            "y": int(round(float(fill_y))),
                        }
                    )
        return interpolated

    def track(self, video_path: str | Path) -> list[dict[str, float | int]]:
        """Track the configured object class in ``video_path``."""
        path = Path(video_path)
        if not path.is_file():
            raise ValueError(f"Video file does not exist: {path}")

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Unable to open video: {path}")

        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        self.fps = raw_fps if np.isfinite(raw_fps) and raw_fps > 0 else 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_size = (width, height)

        frame_detections: list[list[dict[str, float | int]]] = []
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = self.model.predict(
                    frame, device="cpu", conf=self.conf, verbose=False
                )[0]
                frame_detections.append(self._detections(result))
        finally:
            capture.release()

        selected = self._choose_track(frame_detections, self.target_class)
        if self.target_class is not None and not selected:
            logger.warning(
                "Target class %s was not detected; falling back to the object "
                "with the largest total displacement.",
                self.target_class,
            )
            selected = self._fallback_track(frame_detections)

        if not selected:
            raise ValueError("No objects were detected in the video.")
        result_track = self._interpolate(selected, self.fps, max_gap=10)
        if len(result_track) < 5:
            raise ValueError(
                f"Fewer than 5 usable tracking points were found ({len(result_track)})."
            )
        return result_track


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    video = Path(__file__).resolve().parent / "test_video.mp4"
    tracker = VisionTracker()
    points = tracker.track(video)
    print(
        {
            "points": len(points),
            "first": points[0],
            "last": points[-1],
            "fps": tracker.fps,
            "frame_size": tracker.frame_size,
        }
    )