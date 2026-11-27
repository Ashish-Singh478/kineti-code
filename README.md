<div align="center">

# Kineti-Code

**From motion to model: turn a short physics video into a runnable C++17 simulation.**

A multimodal pipeline that fuses computer vision, numerical physics estimation and LLM code synthesis.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=black)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![LangChain](https://img.shields.io/badge/LangChain-Gemini-1C3C3C)
![C++17](https://img.shields.io/badge/Output-C%2B%2B17-00599C?logo=cplusplus&logoColor=white)

</div>

<!-- Add a screenshot or GIF: save it as docs/demo.png, then uncomment the next line -->
<!-- ![Kineti-Code demo](docs/demo.png) -->

---

## Overview

Kineti-Code answers a simple question: *can software watch a moving object and write the program that reproduces its motion?*

A user uploads a 5–10 second clip (for example, a bouncing ball) together with a natural-language instruction. The system tracks the object frame by frame, converts its trajectory into physical quantities, and hands those measured quantities to an LLM, which writes a compilable C++17 simulation. The generated code appears in an in-browser editor, ready to copy or download.

The LLM never sees raw video. It receives **measured, structured physics data**, which keeps generation grounded in what actually happened on screen instead of in the model's guesses.

## How it works

```mermaid
flowchart LR
    A[Video + prompt] --> B[Vision Engine<br/>YOLOv8 detection and tracking]
    B -->|time, x, y series| C[Physics Engine<br/>smoothing, curve fitting, bounce analysis]
    C -->|velocity, angle, g, restitution| D[Code Synthesis<br/>LangChain + Gemini]
    D --> E[C++17 simulation]
    E --> F[Monaco editor<br/>copy / download]
```

| Stage | Module | What it does |
|---|---|---|
| 1. Perception | `backend/vision_engine.py` | Detects the target object with YOLOv8, selects the primary object, follows it across frames, and fills short detection gaps by interpolation. Output: a time series of pixel coordinates. |
| 2. Physics | `backend/physics_engine.py` | Smooths the signal with a Savitzky–Golay filter, flips to a y-up frame, segments flights at bounces, and fits polynomials to recover velocity, launch angle, gravity and coefficient of restitution, with a fit-quality score. |
| 3. Synthesis | `backend/llm_generator.py` | Builds a strict prompt from the measured values and the user's instruction, calls Gemini through LangChain, and post-processes the reply into clean C++17 source. |
| 4. Serving | `backend/main.py` | FastAPI service exposing the full pipeline as a single endpoint. |
| 5. Interface | `frontend/` | React + Tailwind client with drag-and-drop upload, live video preview, physics metrics panel and a Monaco editor for the result. |

## Design decisions

- **Curve fitting over finite differences.** Differentiating noisy pixel tracks twice amplifies noise badly. Kineti-Code fits `x(t)` and `y(t)` polynomials over each flight segment and reads kinematics from the coefficients.
- **Explicit scale handling.** Pixels are not meters. The engine accepts a user-supplied `meters_per_pixel`; without one it assumes `g = 9.81 m/s²` to back out a scale and reports that choice transparently through `scale_source` and `warnings`.
- **Structured data in, code out.** The LLM is constrained to the measured numbers and asked for raw source only, which makes outputs reproducible and checkable.
- **Quality signals travel with the result.** Every response carries `fit_r2` and a `warnings` list so downstream consumers know how much to trust the numbers.

## Quick start

**Requirements:** Python 3.10+, Node.js 20+, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
git clone https://github.com/Ashish-Singh478/kineti-code.git
cd kineti-code
```

### Backend

```bash
cd backend
pip install -r requirements.txt
```

Create `backend/.env` from the template and add your key:

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

```env
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=your_model_id
```

Download the detection weights once:

```bash
mkdir -p models && cd models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
cd ..
```

Run the API:

```bash
python -m uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env        # sets VITE_API_URL=http://localhost:8000
npm run dev
```

Open `http://localhost:5173`, drop in a short clip, describe what you want, and press **Generate simulation**.

## API

`POST /process-video` (multipart form data)

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | MP4 | yes | Short video of the moving object |
| `prompt` | string | yes | What to generate, e.g. "Simulate this bouncing ball using C++17" |
| `meters_per_pixel` | float | no | Real-world scale; improves physical accuracy |

Response:

```json
{
  "code": "#include <iostream> ...",
  "physics": {
    "initial_velocity": 0.0,
    "launch_angle": 0.0,
    "estimated_gravity": 9.81,
    "meters_per_pixel": 0.0,
    "scale_source": "assumed_g",
    "num_bounces": 0,
    "restitution": 0.0,
    "fit_r2": 0.0,
    "warnings": []
  }
}
```

`GET /health` returns `{"status": "ok"}`. Interactive docs are served at `/docs`.

## Project structure

```text
kineti-code/
├── backend/
│   ├── main.py             # FastAPI app and pipeline orchestration
│   ├── vision_engine.py    # Detection, tracking, gap interpolation
│   ├── physics_engine.py   # Smoothing, fitting, bounce analysis
│   ├── llm_generator.py    # Prompt construction and code synthesis
│   └── requirements.txt
└── frontend/
    └── src/                # React client with Monaco editor
```

## Roadmap

**Foundation (in place)**
- [x] End-to-end pipeline: upload, track, analyze, generate, display
- [x] YOLOv8 tracking with interpolation across dropped detections
- [x] Savitzky–Golay smoothing and polynomial trajectory fitting
- [x] Bounce segmentation and coefficient-of-restitution estimate
- [x] Fit-quality score and warnings returned with every result
- [x] Optional real-world scale input
- [x] Editor view with copy and download

**Accuracy and automation (next)**
- [ ] Automatic scale calibration from a known reference object
- [ ] Release-speed estimation for vertical drops and near-vertical motion
- [ ] Strict constant binding so generated code uses only measured values
- [ ] Synthetic ground-truth tests that verify recovered physics against known parabolas

**Closed-loop validation**
- [ ] Compile and run generated C++ automatically
- [ ] Compare the simulated trajectory against the tracked one (RMSE) and feed errors back to the model for self-correction
- [ ] Side-by-side video and simulation playback in the UI

**Scope expansion**
- [ ] Multi-object tracking and collision handling
- [ ] Rotation, spin and drag estimation
- [ ] Additional output targets (Python, Rust, WebAssembly)
- [ ] Docker packaging and one-command deployment
- [ ] Benchmark suite across diverse motion types

## Notes and current limits

- Launch angle is an ill-conditioned estimate when horizontal motion is near zero (a straight drop); the response flags such cases in `warnings`.
- With no `meters_per_pixel` supplied, absolute metric values depend on the assumed gravity constant, and the response says so.
- Free-tier LLM endpoints can return transient 429/503 responses under load. Retrying after a short wait resolves them.
- Do not upload private footage when using a free-tier API key, since providers may use free-tier traffic to improve their products.

## Security

API keys are read from environment variables only. `.env` files are excluded by `.gitignore`; use `.env.example` as the template and never commit real credentials.
