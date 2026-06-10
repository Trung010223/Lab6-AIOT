
"""
Lab 6 - Computer Vision as IoT Sensor

One-file backend for the student lab:
- camera stream from laptop camera or IP camera URL
- snapshot capture
- short video recording
- motion capture
- image upload
- image preprocessing contact sheet
- metadata and event logging
- browser dashboard served from index.html

Run:
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Open:
    http://127.0.0.1:8000/
"""

from __future__ import annotations

import csv
import json
import platform
import re
import threading
import time
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_images"
PROCESSED_DIR = DATA_DIR / "processed_images"
VIDEO_DIR = DATA_DIR / "videos"
DETECTION_DIR = DATA_DIR / "detections"
OUTPUT_DIR = ROOT / "outputs"
METADATA_CSV = OUTPUT_DIR / "image_metadata.csv"
EVENT_CSV = OUTPUT_DIR / "image_event_log.csv"
EXPERIMENT_CSV = OUTPUT_DIR / "parameter_experiment.csv"
INDEX_HTML = ROOT / "index.html"

for folder in [RAW_DIR, PROCESSED_DIR, VIDEO_DIR, DETECTION_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

METADATA_FIELDS = [
    "image_id", "device_id", "timestamp", "source_type", "image_path", "processed_path",
    "width", "height", "brightness", "processing_status", "processing_time_ms", "note"
]

EVENT_FIELDS = [
    "event_id", "image_id", "timestamp", "event_type", "score", "severity", "explanation", "action_hint"
]

EXPERIMENT_FIELDS = [
    "experiment_id", "timestamp", "source", "resolved_source", "width", "height", "target_fps",
    "samples", "blur_kernel", "threshold_value", "canny_low", "canny_high", "avg_processing_ms",
    "achieved_fps", "avg_brightness", "avg_threshold_ratio", "avg_edge_pixels", "camera_connected", "note"
]

MOTION_LATEST: Dict[str, Any] = {
    "motion_detected": False,
    "motion_score": 0,
    "captured_at": None,
    "result": None,
}

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
GROUNDING_DINO_PROCESSOR = None
GROUNDING_DINO_MODEL = None
DINO_STREAM_LOCK = threading.Lock()
DINO_STREAM_STATE: Dict[str, Any] = {
    "running": False,
    "last_started": 0.0,
    "last_finished": 0.0,
    "result": None,
    "error": None,
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_csv(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def relative_url(path: Optional[Path]) -> Optional[str]:
    if not path:
        return None
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
        return f"/files/{rel.as_posix()}"
    except Exception:
        return None


def validate_image_bytes(data: bytes) -> Image.Image:
    try:
        return Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def frame_to_jpeg_bytes(frame_bgr: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame_bgr)
    if not ok:
        raise RuntimeError("Could not encode frame as JPEG")
    return buffer.tobytes()


def compute_brightness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def create_processed_contact_sheet(frame_bgr: np.ndarray, image_id: str) -> Tuple[Path, float, Dict[str, Any]]:
    """Create one observable image containing four processing steps."""
    start = time.perf_counter()
    resized = cv2.resize(frame_bgr, (320, 240))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(gray, 80, 160)

    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    threshold_bgr = cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    def label(tile: np.ndarray, text: str) -> np.ndarray:
        canvas = tile.copy()
        cv2.rectangle(canvas, (0, 0), (320, 30), (255, 255, 255), -1)
        cv2.putText(canvas, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
        return canvas

    top = np.hstack([label(resized, "1. RESIZE"), label(gray_bgr, "2. GRAYSCALE")])
    bottom = np.hstack([label(threshold_bgr, "3. THRESHOLD"), label(edge_bgr, "4. EDGE")])
    sheet = np.vstack([top, bottom])

    out_path = PROCESSED_DIR / f"{image_id}_processed_steps.jpg"
    cv2.imwrite(str(out_path), sheet)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    stats = {"brightness": round(compute_brightness(frame_bgr), 2), "width": int(frame_bgr.shape[1]), "height": int(frame_bgr.shape[0])}
    return out_path, elapsed_ms, stats


def log_image_pipeline(frame_bgr: np.ndarray, source_type: str, device_id: str, note: str = "") -> Dict[str, Any]:
    """Save raw image, preprocess image, write metadata, and create a visual event."""
    image_id = f"img_{uuid.uuid4().hex[:10]}"
    timestamp = now_iso()
    raw_path = RAW_DIR / f"{image_id}.jpg"
    cv2.imwrite(str(raw_path), frame_bgr)

    processed_path, processing_time_ms, stats = create_processed_contact_sheet(frame_bgr, image_id)
    brightness = stats["brightness"]

    metadata_row = {
        "image_id": image_id,
        "device_id": device_id,
        "timestamp": timestamp,
        "source_type": source_type,
        "image_path": str(raw_path.relative_to(ROOT)),
        "processed_path": str(processed_path.relative_to(ROOT)),
        "width": stats["width"],
        "height": stats["height"],
        "brightness": brightness,
        "processing_status": "processed",
        "processing_time_ms": processing_time_ms,
        "note": note,
    }
    append_csv(METADATA_CSV, METADATA_FIELDS, metadata_row)

    if brightness < 70:
        event_type = "LOW_LIGHT"
        severity = "WARNING"
        explanation = "Image brightness is low; later AI inference may be less reliable."
        action_hint = "Improve lighting or review image quality before using the image for object detection."
    else:
        event_type = "IMAGE_PROCESSED"
        severity = "NORMAL"
        explanation = "Image was received, saved, preprocessed, and registered as visual data."
        action_hint = "Continue monitoring or pass the image to Lab 7 object detection."

    event_row = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": image_id,
        "timestamp": timestamp,
        "event_type": event_type,
        "score": brightness,
        "severity": severity,
        "explanation": explanation,
        "action_hint": action_hint,
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, event_row)

    return {
        "image_id": image_id,
        "metadata": metadata_row,
        "event": event_row,
        "raw_image_url": relative_url(raw_path),
        "processed_image_url": relative_url(processed_path),
    }


def load_grounding_dino() -> Tuple[Any, Any]:
    global GROUNDING_DINO_PROCESSOR, GROUNDING_DINO_MODEL
    if GROUNDING_DINO_PROCESSOR is not None and GROUNDING_DINO_MODEL is not None:
        return GROUNDING_DINO_PROCESSOR, GROUNDING_DINO_MODEL
    try:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    except Exception as exc:
        raise RuntimeError("Missing dependencies. Install torch and transformers to use Grounding DINO.") from exc

    processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_MODEL_ID)
    model.eval()
    GROUNDING_DINO_PROCESSOR = processor
    GROUNDING_DINO_MODEL = model
    return processor, model


def draw_detections(frame_bgr: np.ndarray, detections: List[Dict[str, Any]], image_id: str) -> Path:
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        label = f"{det['label']} {det['score']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (20, 180, 90), 2)
        y_text = max(22, y1 - 8)
        cv2.rectangle(annotated, (x1, y_text - 18), (min(x1 + 220, annotated.shape[1] - 1), y_text + 4), (20, 180, 90), -1)
        cv2.putText(annotated, label, (x1 + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    out_path = DETECTION_DIR / f"{image_id}_grounding_dino.jpg"
    cv2.imwrite(str(out_path), annotated)
    return out_path


def overlay_detections(frame_bgr: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.get("box", [0, 0, 0, 0])]
        x1 = max(0, min(x1, annotated.shape[1] - 1))
        x2 = max(0, min(x2, annotated.shape[1] - 1))
        y1 = max(0, min(y1, annotated.shape[0] - 1))
        y2 = max(0, min(y2, annotated.shape[0] - 1))
        label = f"{det.get('label', 'object')} {float(det.get('score', 0)):.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (20, 180, 90), 2)
        y_text = max(22, y1 - 8)
        cv2.rectangle(annotated, (x1, y_text - 18), (min(x1 + 220, annotated.shape[1] - 1), y_text + 4), (20, 180, 90), -1)
        cv2.putText(annotated, label, (x1 + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return annotated


def resize_for_dino_stream(frame_bgr: np.ndarray, max_width: int = 416) -> Tuple[np.ndarray, float, float]:
    height, width = frame_bgr.shape[:2]
    if width <= max_width:
        return frame_bgr, 1.0, 1.0
    scale = max_width / float(width)
    new_size = (max_width, max(1, int(height * scale)))
    resized = cv2.resize(frame_bgr, new_size)
    return resized, width / float(new_size[0]), height / float(new_size[1])


def scale_detection_boxes(detections: List[Dict[str, Any]], scale_x: float, scale_y: float) -> List[Dict[str, Any]]:
    scaled: List[Dict[str, Any]] = []
    for det in detections:
        copied = dict(det)
        x1, y1, x2, y2 = copied.get("box", [0, 0, 0, 0])
        copied["box"] = [
            round(float(x1) * scale_x, 2),
            round(float(y1) * scale_y, 2),
            round(float(x2) * scale_x, 2),
            round(float(y2) * scale_y, 2),
        ]
        scaled.append(copied)
    return scaled


def start_dino_background_detection(frame_bgr: np.ndarray, prompt: str, box_threshold: float, text_threshold: float, interval: float) -> None:
    now = time.perf_counter()
    with DINO_STREAM_LOCK:
        if DINO_STREAM_STATE["running"] or now - float(DINO_STREAM_STATE["last_started"]) < interval:
            return
        DINO_STREAM_STATE["running"] = True
        DINO_STREAM_STATE["last_started"] = now

    frame_copy, scale_x, scale_y = resize_for_dino_stream(frame_bgr)

    def worker() -> None:
        result = classify_with_grounding_dino(frame_copy, prompt=prompt, box_threshold=box_threshold, text_threshold=text_threshold)
        if result.get("status") == "ok":
            result["detections"] = scale_detection_boxes(result.get("detections", []), scale_x, scale_y)
            result["stream_scaled"] = {"scale_x": scale_x, "scale_y": scale_y}
        with DINO_STREAM_LOCK:
            DINO_STREAM_STATE["running"] = False
            DINO_STREAM_STATE["last_finished"] = time.perf_counter()
            if result.get("status") == "ok":
                DINO_STREAM_STATE["result"] = result
                DINO_STREAM_STATE["error"] = None
            else:
                DINO_STREAM_STATE["error"] = result.get("error", result.get("status", "Grounding DINO error"))

    threading.Thread(target=worker, daemon=True).start()


def classify_with_grounding_dino(
    frame_bgr: np.ndarray,
    prompt: str,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
) -> Dict[str, Any]:
    prompt = (prompt or "person. phone. bottle. book. bag. laptop.").strip()
    if not prompt.endswith("."):
        prompt += "."
    image_id = f"det_{uuid.uuid4().hex[:10]}"
    start = time.perf_counter()

    try:
        import torch
        processor, model = load_grounding_dino()
        image_rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inputs = processor(images=image_rgb, text=prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            target_sizes=[image_rgb.size[::-1]],
        )[0]
    except Exception as exc:
        return {
            "image_id": image_id,
            "status": "grounding_dino_unavailable",
            "error": str(exc),
            "prompt": prompt,
            "detections": [],
            "detected_count": 0,
        }

    detections: List[Dict[str, Any]] = []
    boxes = results.get("boxes", [])
    scores = results.get("scores", [])
    labels = results.get("text_labels", results.get("labels", []))
    for box, score, label in zip(boxes, scores, labels):
        detections.append({
            "label": str(label),
            "score": round(float(score), 4),
            "box": [round(float(v), 2) for v in box.tolist()],
        })

    detection_path = draw_detections(frame_bgr, detections, image_id)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    event_row = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": image_id,
        "timestamp": now_iso(),
        "event_type": "GROUNDING_DINO_DETECTED" if detections else "GROUNDING_DINO_NO_OBJECT",
        "score": detections[0]["score"] if detections else 0,
        "severity": "NORMAL",
        "explanation": f"Grounding DINO found {len(detections)} object(s) for prompt: {prompt}",
        "action_hint": "Review annotated image and detection JSON.",
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, event_row)
    return {
        "image_id": image_id,
        "status": "ok",
        "model": GROUNDING_DINO_MODEL_ID,
        "prompt": prompt,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
        "detections": detections,
        "detected_count": len(detections),
        "detection_image_url": relative_url(detection_path),
        "processing_time_ms": elapsed_ms,
        "event": event_row,
    }


CAMERA_BACKENDS = [
    ("default", cv2.CAP_ANY),
    ("directshow", cv2.CAP_DSHOW),
    ("msmf", cv2.CAP_MSMF),
]

IPV4_PATTERN = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?:/.*)?$")


def normalize_camera_source(source: str) -> str:
    source = str(source).strip() or "0"
    lowered = source.lower()
    if lowered in {"auto", "laptop", "webcam"} or source.isdigit():
        return source
    if "://" in source:
        return source
    if IPV4_PATTERN.match(source):
        address, _, path = source.partition("/")
        if ":" in address:
            return f"http://{address}/{path or 'video'}"
        return f"http://{address}:8080/{path or 'video'}"
    return source


def parse_camera_source(source: str) -> Any:
    source = normalize_camera_source(source)
    return int(source) if source.isdigit() else source


def camera_sources_to_try(source: str) -> List[str]:
    source = normalize_camera_source(source)
    if source.lower() in {"auto", "laptop", "webcam"}:
        return [str(i) for i in range(5)]
    return [source]


def camera_backends_to_try(source: str) -> List[Tuple[str, int]]:
    parsed = parse_camera_source(source)
    if not isinstance(parsed, int):
        return [("url/default", cv2.CAP_ANY)]

    if platform.system().lower() == "windows":
        return [("directshow", cv2.CAP_DSHOW), ("default", cv2.CAP_ANY), ("msmf", cv2.CAP_MSMF)]
    return [("default", cv2.CAP_ANY)]


def warmup_capture(cap: cv2.VideoCapture, frames: int = 12) -> Tuple[bool, Optional[np.ndarray]]:
    frame = None
    for _ in range(frames):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            # Some webcams return one or two almost-black frames right after opening.
            if float(np.mean(candidate)) > 3.0:
                frame = candidate
                break
        time.sleep(0.05)
    return frame is not None, frame


def simulated_frame(counter: int = 0, width: int = 640, height: int = 360) -> np.ndarray:
    """Fallback stream when no laptop/IP camera is available."""
    frame = np.full((height, width, 3), 245, dtype=np.uint8)
    x = 30 + (counter * 12) % max(1, width - 180)
    y = 80 + (counter * 7) % max(1, height - 170)
    cv2.rectangle(frame, (x, 120), (x + 130, 240), (40, 140, 240), -1)
    cv2.circle(frame, (width - 110, y), 38, (80, 200, 120), -1)
    cv2.putText(frame, "SIMULATED CAMERA STREAM", (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(frame, "Use source=0 for laptop camera or an IP camera URL", (25, height - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return frame


def open_capture(source: str) -> Tuple[Optional[cv2.VideoCapture], str, Optional[np.ndarray]]:
    for candidate_source in camera_sources_to_try(source):
        parsed = parse_camera_source(candidate_source)
        for backend_name, backend in camera_backends_to_try(candidate_source):
            cap = cv2.VideoCapture(parsed, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = warmup_capture(cap)
            if ok:
                return cap, f"{candidate_source}/{backend_name}", frame

            cap.release()
    return None, "simulated/no_camera", None


def check_camera(source: str) -> Dict[str, Any]:
    cap, source_label, frame = open_capture(source)
    if cap is not None:
        cap.release()
    return {
        "requested_source": source,
        "resolved_source": normalize_camera_source(source),
        "connected": frame is not None,
        "source_label": source_label,
        "width": int(frame.shape[1]) if frame is not None else None,
        "height": int(frame.shape[0]) if frame is not None else None,
        "message": "Camera connected and returned a frame." if frame is not None else "Could not connect to camera; stream will use simulated frames.",
    }


def read_one_frame(source: str = "0") -> Tuple[np.ndarray, str]:
    cap, source_label, first_frame = open_capture(source)
    if cap is None:
        return simulated_frame(0), "simulated"
    frame = first_frame
    if frame is None:
        ok, frame = cap.read()
    else:
        ok = True
    cap.release()
    if not ok or frame is None:
        return simulated_frame(0), "simulated"
    return frame, f"camera:{source_label}"


def stream_frames(source: str = "0") -> Iterable[bytes]:
    cap, opened_label, first_frame = open_capture(source)
    counter = 0
    while True:
        if first_frame is not None:
            frame = first_frame
            first_frame = None
            source_label = f"LIVE_CAMERA {opened_label}"
        elif cap is None:
            frame = simulated_frame(counter)
            source_label = "SIMULATED"
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(counter)
                source_label = "SIMULATED_AFTER_CAMERA_ERROR"
            else:
                source_label = "LIVE_CAMERA"

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (255, 255, 255), -1)
        cv2.putText(frame, f"{source_label} | source={source} | frame={counter}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
        jpg = frame_to_jpeg_bytes(frame)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        counter += 1
        time.sleep(0.08)


def stream_dino_frames(
    source: str = "0",
    prompt: str = "person. phone. bottle. book. bag. laptop.",
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    interval: float = 8.0,
) -> Iterable[bytes]:
    cap, opened_label, first_frame = open_capture(source)
    counter = 0
    read_errors = 0
    interval = max(3.0, float(interval))

    while True:
        try:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
                source_label = f"LIVE_CAMERA {opened_label}"
            elif cap is None:
                frame = simulated_frame(counter)
                source_label = "NO_CAMERA_SIMULATED"
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    read_errors += 1
                    if read_errors >= 5:
                        cap.release()
                        cap, opened_label, first_frame = open_capture(source)
                        read_errors = 0
                    frame = simulated_frame(counter)
                    source_label = "RECONNECTING_CAMERA"
                else:
                    read_errors = 0
                    source_label = f"LIVE_CAMERA {opened_label}"

            if cap is not None:
                start_dino_background_detection(frame, prompt, box_threshold, text_threshold, interval)

            with DINO_STREAM_LOCK:
                result = DINO_STREAM_STATE.get("result")
                running = bool(DINO_STREAM_STATE.get("running"))
                error = DINO_STREAM_STATE.get("error")
                last_finished = float(DINO_STREAM_STATE.get("last_finished") or 0.0)

            detections = result.get("detections", []) if isinstance(result, dict) else []
            display = overlay_detections(frame, detections) if detections else frame.copy()
            age = max(0.0, time.perf_counter() - last_finished) if last_finished else 0.0
            status = f"{len(detections)} OBJECT(S)"
            if running:
                status += " | UPDATING"
            if detections:
                status += f" | age={age:.0f}s"
            if error:
                status = "DINO ERROR"
            cv2.rectangle(display, (0, 0), (display.shape[1], 34), (255, 255, 255), -1)
            cv2.putText(display, f"{source_label} | Grounding DINO {status}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
            jpg = frame_to_jpeg_bytes(display)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            counter += 1
            time.sleep(0.08)
        except GeneratorExit:
            if cap is not None:
                cap.release()
            raise
        except Exception as exc:
            with DINO_STREAM_LOCK:
                DINO_STREAM_STATE["error"] = f"DINO stream recovered from error: {exc}"
            frame = simulated_frame(counter)
            cv2.putText(frame, "DINO STREAM RECOVERING", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_to_jpeg_bytes(frame) + b"\r\n"
            counter += 1
            time.sleep(0.2)


def stream_motion_frames(source: str = "0", threshold: int = 25, min_area: int = 5000, cooldown: float = 2.0) -> Iterable[bytes]:
    cap, opened_label, first_frame = open_capture(source)
    counter = 0
    prev_gray = None
    last_capture_time = 0.0
    read_errors = 0
    threshold = max(1, min(int(threshold), 255))
    min_area = max(10, int(min_area))
    cooldown = max(0.5, float(cooldown))

    while True:
        try:
            if first_frame is not None:
                frame = first_frame
                first_frame = None
                source_label = f"LIVE_CAMERA {opened_label}"
            elif cap is None:
                frame = simulated_frame(counter)
                source_label = "NO_CAMERA_SIMULATED"
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    read_errors += 1
                    if read_errors >= 5:
                        cap.release()
                        cap, opened_label, first_frame = open_capture(source)
                        read_errors = 0
                    frame = simulated_frame(counter)
                    source_label = "RECONNECTING_CAMERA"
                else:
                    read_errors = 0
                    source_label = f"LIVE_CAMERA {opened_label}"

            gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            score = 0.0
            motion_detected = False

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
                mask = cv2.dilate(mask, None, iterations=2)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                score = float(sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= float(min_area)))
                motion_detected = score >= float(min_area)

            prev_gray = gray
            now = time.perf_counter()
            if motion_detected and now - last_capture_time >= cooldown and cap is not None:
                try:
                    result = log_image_pipeline(frame, source_type="motion_auto", device_id=f"camera:{source}", note=f"motion_score={round(score, 2)}, threshold={threshold}, min_area={min_area}")
                    motion_event = {
                        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                        "image_id": result["image_id"],
                        "timestamp": now_iso(),
                        "event_type": "MOTION_DETECTED",
                        "score": round(score, 2),
                        "severity": "WARNING",
                        "explanation": "Motion was detected while camera monitoring was enabled.",
                        "action_hint": "Review the captured image in the dashboard.",
                    }
                    append_csv(EVENT_CSV, EVENT_FIELDS, motion_event)
                    result["motion_event"] = motion_event
                    result["motion_detected"] = True
                    result["motion_score"] = round(score, 2)
                    MOTION_LATEST.update({
                        "motion_detected": True,
                        "motion_score": round(score, 2),
                        "captured_at": now_iso(),
                        "result": result,
                        "error": None,
                    })
                    last_capture_time = now
                except Exception as exc:
                    MOTION_LATEST.update({
                        "motion_detected": False,
                        "motion_score": round(score, 2),
                        "captured_at": now_iso(),
                        "result": None,
                        "error": f"Could not save motion image: {exc}",
                    })
                    last_capture_time = now

            overlay_color = (60, 180, 75) if motion_detected else (255, 255, 255)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), overlay_color, -1)
            cv2.putText(frame, f"{source_label} | motion={'YES' if motion_detected else 'NO'} | score={round(score, 1)}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
            jpg = frame_to_jpeg_bytes(frame)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            counter += 1
            time.sleep(0.08)
        except GeneratorExit:
            if cap is not None:
                cap.release()
            raise
        except Exception as exc:
            MOTION_LATEST.update({
                "motion_detected": False,
                "motion_score": 0,
                "captured_at": now_iso(),
                "result": None,
                "error": f"Motion stream recovered from error: {exc}",
            })
            frame = simulated_frame(counter)
            cv2.putText(frame, "MOTION STREAM RECOVERING", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_to_jpeg_bytes(frame) + b"\r\n"
            counter += 1
            time.sleep(0.2)


def record_short_video(source: str, seconds: int = 5) -> Dict[str, Any]:
    seconds = max(1, min(int(seconds), 30))
    cap, opened_label, first_frame = open_capture(source)
    fps = 10
    width, height = 640, 360
    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    out_path = VIDEO_DIR / f"{video_id}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frame_count = 0
    start = time.perf_counter()

    while time.perf_counter() - start < seconds:
        if first_frame is not None:
            frame = first_frame
            first_frame = None
        elif cap is None:
            frame = simulated_frame(frame_count, width, height)
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(frame_count, width, height)
        frame = cv2.resize(frame, (width, height))
        writer.write(frame)
        frame_count += 1
        time.sleep(1.0 / fps)

    if cap is not None:
        cap.release()
    writer.release()

    event_row = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": video_id,
        "timestamp": now_iso(),
        "event_type": "VIDEO_RECORDED",
        "score": frame_count,
        "severity": "NORMAL",
        "explanation": f"Recorded a short video clip with {frame_count} frames.",
        "action_hint": "Use the video clip for later review or image analysis.",
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, event_row)
    return {"video_id": video_id, "video_path": str(out_path.relative_to(ROOT)), "video_url": relative_url(out_path), "seconds": seconds, "frames": frame_count, "event": event_row}


def motion_capture(
    source: str,
    seconds: int = 8,
    threshold: int = 25,
    min_area: int = 800,
    save_when_no_motion: bool = True,
    allow_simulated: bool = True,
) -> Dict[str, Any]:
    """Capture the most changed frame and create a motion event."""
    seconds = max(1, min(int(seconds), 30))
    cap, opened_label, first_frame = open_capture(source)
    if cap is None and not allow_simulated:
        return {
            "motion_detected": False,
            "frames_seen": 0,
            "motion_score": 0,
            "threshold": threshold,
            "min_area": min_area,
            "camera_connected": False,
            "message": "Camera is not available. Stop live stream or check the camera source, then try again.",
        }

    prev_gray = None
    best_frame = None
    best_score = 0.0
    frames_seen = 0
    start = time.perf_counter()

    while time.perf_counter() - start < seconds:
        if first_frame is not None:
            frame = first_frame
            first_frame = None
        elif cap is None:
            frame = simulated_frame(frames_seen)
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(frames_seen)
        frames_seen += 1
        gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            mask = cv2.dilate(mask, None, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            score = float(sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) >= float(min_area)))
            if score > best_score:
                best_score = score
                best_frame = frame.copy()
        prev_gray = gray
        time.sleep(0.08)

    if cap is not None:
        cap.release()
    if best_frame is None:
        best_frame = simulated_frame(frames_seen)

    motion_detected = best_score >= float(min_area)
    if not motion_detected and not save_when_no_motion:
        return {
            "motion_detected": False,
            "frames_seen": frames_seen,
            "motion_score": round(best_score, 2),
            "threshold": threshold,
            "min_area": min_area,
            "camera_connected": cap is not None,
            "message": "No significant motion detected; image was not saved.",
        }

    result = log_image_pipeline(best_frame, source_type="motion_capture", device_id=f"camera:{source}", note=f"motion_score={round(best_score, 2)}, threshold={threshold}, min_area={min_area}")
    motion_event = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": result["image_id"],
        "timestamp": now_iso(),
        "event_type": "MOTION_DETECTED" if motion_detected else "NO_SIGNIFICANT_MOTION",
        "score": round(best_score, 2),
        "severity": "WARNING" if motion_detected else "NORMAL",
        "explanation": "Frame difference exceeded threshold." if motion_detected else "No significant frame difference was detected.",
        "action_hint": "Review captured image and keep the event in the dashboard." if motion_detected else "Continue visual monitoring.",
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, motion_event)
    result["motion_event"] = motion_event
    result["motion_detected"] = motion_detected
    result["frames_seen"] = frames_seen
    result["motion_score"] = round(best_score, 2)
    result["camera_connected"] = cap is not None
    return result


def make_odd_kernel(value: int) -> int:
    value = max(0, int(value))
    if value == 0:
        return 0
    return value if value % 2 == 1 else value + 1


def run_parameter_experiment(
    source: str,
    width: int = 640,
    height: int = 480,
    target_fps: int = 10,
    samples: int = 20,
    blur_kernel: int = 0,
    threshold_value: int = 120,
    canny_low: int = 80,
    canny_high: int = 160,
    note: str = "",
) -> Dict[str, Any]:
    width = max(160, min(int(width), 1920))
    height = max(120, min(int(height), 1080))
    target_fps = max(1, min(int(target_fps), 30))
    samples = max(1, min(int(samples), 120))
    blur_kernel = make_odd_kernel(blur_kernel)
    threshold_value = max(0, min(int(threshold_value), 255))
    canny_low = max(0, min(int(canny_low), 255))
    canny_high = max(canny_low + 1, min(int(canny_high), 255))

    cap, opened_label, first_frame = open_capture(source)
    connected = cap is not None
    frame_delay = 1.0 / target_fps
    brightness_values: List[float] = []
    threshold_ratios: List[float] = []
    edge_pixels: List[int] = []
    processing_times: List[float] = []
    frames_seen = 0
    experiment_start = time.perf_counter()

    for i in range(samples):
        if first_frame is not None:
            frame = first_frame
            first_frame = None
        elif cap is None:
            frame = simulated_frame(i, width, height)
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(i, width, height)

        start = time.perf_counter()
        resized = cv2.resize(frame, (width, height))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        if blur_kernel > 0:
            gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
        _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(gray, canny_low, canny_high)
        processing_times.append((time.perf_counter() - start) * 1000.0)

        brightness_values.append(float(np.mean(gray)))
        threshold_ratios.append(float(np.count_nonzero(mask)) / float(mask.size))
        edge_pixels.append(int(np.count_nonzero(edges)))
        frames_seen += 1
        time.sleep(frame_delay)

    if cap is not None:
        cap.release()

    elapsed = max(time.perf_counter() - experiment_start, 0.001)
    avg_processing_ms = round(float(np.mean(processing_times)), 2)
    achieved_fps = round(frames_seen / elapsed, 2)
    result = {
        "experiment_id": f"exp_{uuid.uuid4().hex[:10]}",
        "timestamp": now_iso(),
        "source": source,
        "resolved_source": normalize_camera_source(source),
        "width": width,
        "height": height,
        "target_fps": target_fps,
        "samples": frames_seen,
        "blur_kernel": blur_kernel,
        "threshold_value": threshold_value,
        "canny_low": canny_low,
        "canny_high": canny_high,
        "avg_processing_ms": avg_processing_ms,
        "achieved_fps": achieved_fps,
        "avg_brightness": round(float(np.mean(brightness_values)), 2),
        "avg_threshold_ratio": round(float(np.mean(threshold_ratios)), 4),
        "avg_edge_pixels": round(float(np.mean(edge_pixels)), 2),
        "camera_connected": connected,
        "source_label": opened_label,
        "note": note,
    }
    append_csv(EXPERIMENT_CSV, EXPERIMENT_FIELDS, result)
    return result


app = FastAPI(title="Lab 6 - Computer Vision as IoT Sensor", description="Camera stream, snapshot, video, motion, metadata, image event and dashboard.")
app.mount("/files", StaticFiles(directory=str(ROOT)), name="files")


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/dashboard")
def dashboard() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/camera-demo")
def camera_demo() -> RedirectResponse:
    return RedirectResponse("/")


@app.get("/image-demo")
def image_demo() -> RedirectResponse:
    return RedirectResponse("/")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "lab": "Lab 6 - Computer Vision as IoT Sensor", "outputs": {"metadata_csv": str(METADATA_CSV.relative_to(ROOT)), "event_csv": str(EVENT_CSV.relative_to(ROOT))}}


@app.get("/camera-status")
def camera_status(source: str = Query("0", description="0/auto for laptop camera, IP address, or full IP camera URL")) -> Dict[str, Any]:
    return check_camera(source)


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...), device_id: str = "upload_client") -> Dict[str, Any]:
    data = await file.read()
    img = validate_image_bytes(data)
    return log_image_pipeline(pil_to_bgr(img), source_type="upload", device_id=device_id, note=f"filename={file.filename}")


@app.post("/upload-classify")
async def upload_classify(
    file: UploadFile = File(...),
    prompt: str = "person. phone. bottle. book. bag. laptop.",
    box_threshold: float = Query(0.30, ge=0.01, le=1.0),
    text_threshold: float = Query(0.25, ge=0.01, le=1.0),
) -> Dict[str, Any]:
    data = await file.read()
    img = validate_image_bytes(data)
    frame = pil_to_bgr(img)
    pipeline_result = log_image_pipeline(frame, source_type="upload_classify", device_id="grounding_dino_upload", note=f"filename={file.filename}")
    detection_result = classify_with_grounding_dino(frame, prompt=prompt, box_threshold=box_threshold, text_threshold=text_threshold)
    pipeline_result["grounding_dino"] = detection_result
    if detection_result.get("detection_image_url"):
        pipeline_result["detection_image_url"] = detection_result["detection_image_url"]
    return pipeline_result


@app.get("/snapshot")
def snapshot(source: str = Query("0", description="0 for laptop camera, or IP camera/video URL")) -> Dict[str, Any]:
    frame, source_type = read_one_frame(source)
    return log_image_pipeline(frame, source_type=source_type, device_id=f"camera:{source}", note="snapshot button")


@app.get("/snapshot-classify")
def snapshot_classify(
    source: str = Query("0", description="0 for laptop camera, or IP camera/video URL"),
    prompt: str = Query("person. phone. bottle. book. bag. laptop."),
    box_threshold: float = Query(0.30, ge=0.01, le=1.0),
    text_threshold: float = Query(0.25, ge=0.01, le=1.0),
) -> Dict[str, Any]:
    frame, source_type = read_one_frame(source)
    pipeline_result = log_image_pipeline(frame, source_type=f"{source_type}_classify", device_id=f"camera:{source}", note="snapshot + grounding dino")
    detection_result = classify_with_grounding_dino(frame, prompt=prompt, box_threshold=box_threshold, text_threshold=text_threshold)
    pipeline_result["grounding_dino"] = detection_result
    if detection_result.get("detection_image_url"):
        pipeline_result["detection_image_url"] = detection_result["detection_image_url"]
    return pipeline_result


@app.get("/record-video")
def record_video(source: str = Query("0"), seconds: int = Query(5, ge=1, le=30)) -> Dict[str, Any]:
    return record_short_video(source, seconds=seconds)


@app.get("/motion-capture")
def motion_capture_endpoint(
    source: str = Query("0"),
    seconds: int = Query(8, ge=1, le=30),
    threshold: int = Query(25, ge=1, le=255),
    min_area: int = Query(3000, ge=10, le=50000),
    save_when_no_motion: bool = Query(True),
    allow_simulated: bool = Query(True),
) -> Dict[str, Any]:
    return motion_capture(
        source,
        seconds=seconds,
        threshold=threshold,
        min_area=min_area,
        save_when_no_motion=save_when_no_motion,
        allow_simulated=allow_simulated,
    )


@app.get("/parameter-experiment")
def parameter_experiment(
    source: str = Query("0"),
    width: int = Query(640, ge=160, le=1920),
    height: int = Query(480, ge=120, le=1080),
    fps: int = Query(10, ge=1, le=30),
    samples: int = Query(20, ge=1, le=120),
    blur: int = Query(0, ge=0, le=31),
    threshold: int = Query(120, ge=0, le=255),
    canny_low: int = Query(80, ge=0, le=255),
    canny_high: int = Query(160, ge=1, le=255),
    note: str = "",
) -> Dict[str, Any]:
    return run_parameter_experiment(
        source=source,
        width=width,
        height=height,
        target_fps=fps,
        samples=samples,
        blur_kernel=blur,
        threshold_value=threshold,
        canny_low=canny_low,
        canny_high=canny_high,
        note=note,
    )


@app.get("/video_feed")
def video_feed(source: str = Query("0")) -> StreamingResponse:
    return StreamingResponse(stream_frames(source), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/dino_feed")
def dino_feed(
    source: str = Query("0"),
    prompt: str = Query("person. phone. bottle. book. bag. laptop."),
    box_threshold: float = Query(0.30, ge=0.01, le=1.0),
    text_threshold: float = Query(0.25, ge=0.01, le=1.0),
    interval: float = Query(8.0, ge=3.0, le=60.0),
) -> StreamingResponse:
    with DINO_STREAM_LOCK:
        DINO_STREAM_STATE.update({"running": False, "last_started": 0.0, "last_finished": 0.0, "result": None, "error": None})
    return StreamingResponse(
        stream_dino_frames(source, prompt=prompt, box_threshold=box_threshold, text_threshold=text_threshold, interval=interval),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/dino-latest")
def dino_latest() -> Dict[str, Any]:
    with DINO_STREAM_LOCK:
        return dict(DINO_STREAM_STATE)


@app.get("/motion_feed")
def motion_feed(
    source: str = Query("0"),
    threshold: int = Query(25, ge=1, le=255),
    min_area: int = Query(5000, ge=10, le=50000),
    cooldown: float = Query(2.0, ge=0.5, le=30.0),
) -> StreamingResponse:
    MOTION_LATEST.update({"motion_detected": False, "motion_score": 0, "captured_at": None, "result": None})
    return StreamingResponse(
        stream_motion_frames(source, threshold=threshold, min_area=min_area, cooldown=cooldown),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/motion-latest")
def motion_latest() -> Dict[str, Any]:
    return MOTION_LATEST


@app.get("/metadata")
def metadata(limit: int = 20) -> Dict[str, Any]:
    rows = read_csv(METADATA_CSV)
    return {"count": len(rows), "items": rows[-limit:]}


@app.get("/events")
def events(limit: int = 20) -> Dict[str, Any]:
    rows = read_csv(EVENT_CSV)
    return {"count": len(rows), "items": rows[-limit:]}


@app.get("/experiments")
def experiments(limit: int = 20) -> Dict[str, Any]:
    rows = read_csv(EXPERIMENT_CSV)
    return {"count": len(rows), "items": rows[-limit:]}


@app.get("/latest")
def latest() -> Dict[str, Any]:
    meta_rows = read_csv(METADATA_CSV)
    event_rows = read_csv(EVENT_CSV)
    latest_meta = meta_rows[-1] if meta_rows else None
    raw_url = processed_url = None
    if latest_meta:
        raw_url = relative_url(ROOT / latest_meta.get("image_path", ""))
        processed_url = relative_url(ROOT / latest_meta.get("processed_path", ""))
    return {"latest_metadata": latest_meta, "latest_event": event_rows[-1] if event_rows else None, "raw_image_url": raw_url, "processed_image_url": processed_url, "metadata_count": len(meta_rows), "event_count": len(event_rows)}


if __name__ == "__main__":
    frame = simulated_frame(1)
    result = log_image_pipeline(frame, source_type="script", device_id="local_smoke", note="python app.py smoke test")
    print(json.dumps(result, indent=2, ensure_ascii=False))
