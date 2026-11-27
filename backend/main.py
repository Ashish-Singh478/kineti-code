"""FastAPI application for video-to-C++ physics simulation generation."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
    from .llm_generator import generate_cpp
    from .physics_engine import PhysicsCalculator
    from .vision_engine import VisionTracker
except ImportError:
    from llm_generator import generate_cpp
    from physics_engine import PhysicsCalculator
    from vision_engine import VisionTracker


MAX_VIDEO_BYTES = 50 * 1024 * 1024
ALLOWED_ORIGINS = ["http://localhost:3000", "http://localhost:5173"]

app = FastAPI(title="Kineti-Code API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tracker: VisionTracker | None = None


@app.on_event("startup")
def load_tracker() -> None:
    """Load the YOLO model once when the application starts."""
    global tracker
    tracker = VisionTracker()


@app.get("/health")
def health() -> dict[str, str]:
    """Return a lightweight service health response."""
    return {"status": "ok"}


def _validate_upload(file: UploadFile) -> None:
    filename = file.filename or ""
    if Path(filename).suffix.lower() != ".mp4":
        raise HTTPException(status_code=400, detail="Only .mp4 video files are accepted.")
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file must have a video content type.",
        )


def _save_upload(file: UploadFile) -> str:
    """Save an upload while enforcing the request-size limit."""
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".mp4", prefix="kineti-code-", delete=False
        ) as temporary:
            temporary_path = temporary.name
            total_bytes = 0
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail="Video file exceeds the 50 MB maximum size.",
                    )
                temporary.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")
        return temporary_path
    except HTTPException:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)
        raise
    except OSError as exc:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)
        raise HTTPException(
            status_code=400, detail=f"Unable to save uploaded video: {exc}"
        ) from exc


@app.post("/process-video")
def process_video(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    meters_per_pixel: float | None = Form(None),
) -> dict[str, object]:
    """Track, calculate physics, and generate C++ for one uploaded video."""
    _validate_upload(file)
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    if meters_per_pixel is not None and (
        not math.isfinite(meters_per_pixel) or meters_per_pixel <= 0
    ):
        raise HTTPException(
            status_code=400,
            detail="meters_per_pixel must be a finite positive number.",
        )
    if tracker is None:
        raise HTTPException(status_code=500, detail="Vision tracker is not initialized.")

    temporary_path = _save_upload(file)
    try:
        try:
            track = tracker.track(temporary_path)
            physics = PhysicsCalculator(track, meters_per_pixel).calculate()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Tracking failed: {exc}") from exc

        try:
            code = generate_cpp(physics, prompt)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=500, detail=f"C++ generation failed: {exc}"
            ) from exc
        return {"code": code, "physics": physics}
    finally:
        Path(temporary_path).unlink(missing_ok=True)
        file.file.close()


if __name__ == "__main__":
    import json

    video = Path(__file__).resolve().parent / "test_video.mp4"
    if tracker is None:
        tracker = VisionTracker()
    track = tracker.track(video)
    physics = PhysicsCalculator(track).calculate()
    print(json.dumps({"track_points": len(track), "physics": physics}, indent=2))