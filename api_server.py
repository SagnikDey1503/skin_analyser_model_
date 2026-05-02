"""
HTTP API for FaceAnalyzer — used by SkinnFit Next.js /api/scan.

Run (from repo root, venv active):
  export FACE_ANALYSIS_API_KEY=optional-secret
  uvicorn api_server:app --host 0.0.0.0 --port 8765

Env:
  FACE_ANALYSIS_CHECKPOINT — default checkpoints/face_analyzer_full.pt
  FACE_ANALYSIS_API_KEY    — if set, require header X-API-Key
  CORS_ORIGINS             — comma-separated, default *
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

from models.face_analyzer import FaceAnalyzer
from utils.device import get_device

CHECKPOINT = Path(os.environ.get("FACE_ANALYSIS_CHECKPOINT", "checkpoints/face_analyzer_full.pt"))
API_KEY = os.environ.get("FACE_ANALYSIS_API_KEY", "").strip()

MODEL: FaceAnalyzer | None = None
DEVICE: torch.device | None = None


def severity_to_clarity(s: float) -> int:
    """Map 1–5 severity to 0–100 where higher = better (clearer / healthier)."""
    s = max(1.0, min(5.0, float(s)))
    return int(round(100.0 - (s - 1.0) / 4.0 * 100.0))


def preprocess_rgb(arr: np.ndarray) -> torch.Tensor:
    t = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    img = Image.fromarray(arr).convert("RGB")
    return t(img).unsqueeze(0)


def extract_regions(
    wrinkle_mask: np.ndarray, acne_obj: np.ndarray, max_total: int = 12
) -> list[dict]:
    regions: list[dict] = []
    gh, gw = acne_obj.shape
    thr = max(0.5, float(acne_obj.mean()) + 1.5 * float(acne_obj.std()))
    acne_cands: list[tuple[float, float, float]] = []
    for gy in range(gh):
        for gx in range(gw):
            v = float(acne_obj[gy, gx])
            if v > thr:
                cx = (gx + 0.5) / gw * 100.0
                cy = (gy + 0.5) / gh * 100.0
                acne_cands.append((v, cx, cy))
    acne_cands.sort(key=lambda x: -x[0])
    for _, cx, cy in acne_cands[:6]:
        regions.append(
            {
                "issue": "Acne",
                "coordinates": {"x": round(cx, 1), "y": round(cy, 1)},
            }
        )

    h, w = wrinkle_mask.shape
    ys, xs = np.where(wrinkle_mask > 0.45)
    if len(xs) > 0:
        n = min(4, len(xs))
        if n == len(xs):
            pick = range(n)
        else:
            pick = np.linspace(0, len(xs) - 1, n, dtype=int)
        for i in pick:
            x_pct = float(xs[i]) / w * 100.0
            y_pct = float(ys[i]) / h * 100.0
            regions.append(
                {
                    "issue": "Wrinkle",
                    "coordinates": {"x": round(x_pct, 1), "y": round(y_pct, 1)},
                }
            )

    return regions[:max_total]


def draw_wrinkle_overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Warm tint on wrinkle-prone pixels (same logic as Gradio `app.py`)."""
    overlay = img.copy()
    mask_r = cv2.resize(mask, (img.shape[1], img.shape[0]))
    binary = (mask_r > 0.3).astype(np.uint8)
    overlay[binary == 1, 2] = np.clip(overlay[binary == 1, 2].astype(int) + 100, 0, 255).astype(
        np.uint8
    )
    overlay[binary == 1, 0] = np.clip(overlay[binary == 1, 0].astype(int) + 50, 0, 255).astype(
        np.uint8
    )
    return overlay


def draw_acne_overlay(img: np.ndarray, obj_map: np.ndarray) -> np.ndarray:
    overlay = img.copy()
    h, w = overlay.shape[:2]
    gh, gw = obj_map.shape
    threshold = max(0.5, float(obj_map.mean()) + 1.5 * float(obj_map.std()))
    for gy in range(gh):
        for gx in range(gw):
            if obj_map[gy, gx] > threshold:
                cx = int((gx + 0.5) / gw * w)
                cy = int((gy + 0.5) / gh * h)
                conf = (float(obj_map[gy, gx]) - threshold) / max(1.0 - threshold, 0.01)
                r = int(max(5, conf * 15))
                cv2.circle(overlay, (cx, cy), r, (0, 0, 255), 2)
    return overlay


def draw_combined_overlay(
    img_rgb: np.ndarray, wrinkle_mask: np.ndarray, acne_obj: np.ndarray
) -> np.ndarray:
    """Wrinkle tint + red acne circles (RGB uint8)."""
    return draw_acne_overlay(
        draw_wrinkle_overlay(img_rgb.copy(), wrinkle_mask), acne_obj
    )


def overlay_to_data_uri_jpeg(rgb: np.ndarray, quality: int = 88) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok or buf is None:
        return ""
    b64 = base64.standard_b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def load_model() -> None:
    global MODEL, DEVICE
    DEVICE = get_device()
    MODEL = FaceAnalyzer(n_isgd_labels=7).to(DEVICE)
    if CHECKPOINT.exists():
        try:
            state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
        except TypeError:
            state = torch.load(CHECKPOINT, map_location=DEVICE)
        MODEL.cls_head.load_state_dict(state["cls"])
        MODEL.wrinkle_head.load_state_dict(state["wrinkle"])
        MODEL.acne_head.load_state_dict(state["acne"])
    MODEL.eval()
    print(f"FaceAnalyzer loaded on {DEVICE} (checkpoint={CHECKPOINT.exists()})")


app = FastAPI(title="Face Analysis Inference", version="1.0.0")
_origins = os.environ.get("CORS_ORIGINS", "*").strip()
_allow = [o.strip() for o in _origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    load_model()


def _check_api_key(x_api_key: str | None) -> None:
    if not API_KEY:
        return
    if (x_api_key or "").strip() != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "device": str(DEVICE), "checkpoint": str(CHECKPOINT)}


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    _check_api_key(x_api_key)
    if MODEL is None or DEVICE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    raw = await image.read()
    if not raw or len(raw) < 32:
        raise HTTPException(status_code=400, detail="Empty or invalid image")

    try:
        arr = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}") from e

    tensor = preprocess_rgb(arr).to(DEVICE)
    with torch.no_grad():
        results = MODEL.predict_all(tensor)

    def f(name: str) -> float:
        t = results[name]
        v = t.squeeze().item() if t.numel() == 1 else float(t[0].item())
        return round(float(v), 2)

    active_acne = f("active_acne")
    skin_quality = f("skin_quality")
    wrinkle_sev = f("wrinkles")
    sagging = f("sagging_volume")
    under_eye = f("under_eye")
    hair_health = f("hair_health")
    pig_tensor = f("pigmentation")

    # Placeholder pigmentation head (always ~2.5) → report as N/A
    pigmentation_model: float | None
    if abs(pig_tensor - 2.5) < 0.01:
        pigmentation_model = None
        pigmentation_100 = 72
    else:
        pigmentation_model = pig_tensor
        pigmentation_100 = severity_to_clarity(pig_tensor)

    model_feature_scores: dict[str, float | None] = {
        "active_acne": active_acne,
        "skin_quality": skin_quality,
        "wrinkle_severity": wrinkle_sev,
        "sagging_volume": sagging,
        "under_eye": under_eye,
        "hair_health": hair_health,
        "pigmentation_model": pigmentation_model,
    }

    acne_100 = severity_to_clarity(active_acne)
    wrinkles_100 = severity_to_clarity(wrinkle_sev)
    hydration_100 = severity_to_clarity(skin_quality)
    texture_100 = int(
        round(
            (
                severity_to_clarity(sagging)
                + severity_to_clarity(under_eye)
                + severity_to_clarity(hair_health)
            )
            / 3.0
        )
    )
    overall = int(
        round(
            (
                acne_100
                + wrinkles_100
                + pigmentation_100
                + hydration_100
                + texture_100
            )
            / 5.0
        )
    )

    wm = results["wrinkle_mask"][0, 0].cpu().numpy()
    ao = results["acne_objectness"][0].cpu().numpy()
    detected = extract_regions(wm, ao)

    overlay_data_uri = ""
    try:
        max_side = 960
        h0, w0 = arr.shape[0], arr.shape[1]
        if max(h0, w0) > max_side:
            scale = max_side / max(h0, w0)
            nw, nh = int(w0 * scale), int(h0 * scale)
            disp = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            disp = arr.copy()
        combined_rgb = draw_combined_overlay(disp, wm, ao)
        overlay_data_uri = overlay_to_data_uri_jpeg(combined_rgb)
    except Exception as e:
        print(f"overlay build failed: {e}")

    return {
        "ok": True,
        "metrics": {
            "acne": acne_100,
            "wrinkles": wrinkles_100,
            "pigmentation": pigmentation_100,
            "hydration": hydration_100,
            "texture": texture_100,
            "overall_score": overall,
        },
        "modelFeatureScores": model_feature_scores,
        "detected_regions": detected,
        **({"overlayDataUri": overlay_data_uri} if overlay_data_uri else {}),
    }


async def _decode_upload_async(upload: UploadFile) -> np.ndarray:
    raw = await upload.read()
    if not raw or len(raw) < 32:
        raise HTTPException(status_code=400, detail="Empty or invalid image")
    try:
        return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}") from e


@app.post("/analyze_v2")
async def analyze_v2(
    centre: UploadFile = File(..., description="Front neutral"),
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    eyes_closed: UploadFile = File(...),
    smiling: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict:
    """
    Five-angle kAI analysis. Primary inference on `centre`; smiling vs centre for dynamic wrinkle proxy.
    Eight clinical parameters remain pending until dedicated heads + in-clinic calibration exist.
    """
    _check_api_key(x_api_key)
    if MODEL is None or DEVICE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    arr_c = await _decode_upload_async(centre)
    await _decode_upload_async(left)
    await _decode_upload_async(right)
    await _decode_upload_async(eyes_closed)
    arr_s = await _decode_upload_async(smiling)

    tensor_c = preprocess_rgb(arr_c).to(DEVICE)
    tensor_s = preprocess_rgb(arr_s).to(DEVICE)
    with torch.no_grad():
        results_c = MODEL.predict_all(tensor_c)
        results_s = MODEL.predict_all(tensor_s)

    def f(res: dict, name: str) -> float:
        t = res[name]
        v = t.squeeze().item() if t.numel() == 1 else float(t[0].item())
        return round(float(v), 2)

    active_acne = f(results_c, "active_acne")
    skin_quality_sev = f(results_c, "skin_quality")
    wrinkle_sev = f(results_c, "wrinkles")
    sagging = f(results_c, "sagging_volume")

    wm_c = results_c["wrinkle_mask"][0, 0].cpu().numpy()
    wm_s = results_s["wrinkle_mask"][0, 0].cpu().numpy()
    ao_c = results_c["acne_objectness"][0].cpu().numpy()

    # Dynamic wrinkle activity proxy: extra activation in smile vs neutral (0–1 scale)
    diff = np.abs(wm_s.astype(np.float64) - wm_c.astype(np.float64))
    dynamic_proxy = float(np.clip(diff.mean() * 2.0, 0.0, 1.0))
    static_proxy = float(np.clip(wm_c.mean(), 0.0, 1.0))

    acne_100 = severity_to_clarity(active_acne)
    wrinkles_100 = severity_to_clarity(wrinkle_sev)
    elasticity_100 = severity_to_clarity(sagging)
    skin_quality_100 = severity_to_clarity(skin_quality_sev)

    # Pigmentation head is a stub in FaceAnalyzer — always pending in v2
    pig_tensor = f(results_c, "pigmentation")
    pigmentation_is_stub = abs(pig_tensor - 2.5) < 0.01

    def param_ai(key: str, value: int, extras: dict | None = None) -> dict:
        out = {"value": value, "source": "ai", "severity_flag": False}
        if extras:
            out["extras"] = extras
        return {key: out}

    def param_pending(key: str) -> dict:
        return {key: {"value": None, "source": "pending", "severity_flag": False}}

    wr_extras = {
        "dynamic_wrinkle_proxy": round(dynamic_proxy, 4),
        "static_wrinkle_proxy": round(static_proxy, 4),
    }
    params: dict = {}
    params.update(param_ai("acne_pimples", acne_100))
    params.update(param_ai("wrinkles", wrinkles_100, wr_extras))
    params.update(param_ai("elasticity", elasticity_100))
    params.update(param_ai("skin_quality", skin_quality_100))
    params.update(param_pending("acne_scars"))
    params.update(param_pending("pores"))
    if pigmentation_is_stub:
        params.update(param_pending("pigmentation"))
    else:
        params.update(param_ai("pigmentation", severity_to_clarity(pig_tensor)))
    params.update(param_pending("uniformity"))
    params.update(param_pending("sebum"))
    params.update(param_pending("hydration"))
    params.update(param_pending("redness"))
    params.update(param_pending("tone_evenness"))
    params.update(param_pending("uv_damage"))

    ai_values = [acne_100, wrinkles_100, elasticity_100, skin_quality_100]
    if not pigmentation_is_stub:
        ai_values.append(severity_to_clarity(pig_tensor))
    overall_kai = int(round(sum(ai_values) / len(ai_values)))

    detected = extract_regions(wm_c, ao_c)
    overlay_data_uri = ""
    try:
        max_side = 960
        h0, w0 = arr_c.shape[0], arr_c.shape[1]
        if max(h0, w0) > max_side:
            scale = max_side / max(h0, w0)
            nw, nh = int(w0 * scale), int(h0 * scale)
            disp = cv2.resize(arr_c, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            disp = arr_c.copy()
        combined_rgb = draw_combined_overlay(disp, wm_c, ao_c)
        overlay_data_uri = overlay_to_data_uri_jpeg(combined_rgb)
    except Exception as e:
        print(f"overlay build failed (v2): {e}")

    return {
        "ok": True,
        "overallKaiScore": overall_kai,
        "params": params,
        "legacyMetrics": {
            "acne": acne_100,
            "wrinkles": wrinkles_100,
            "pigmentation": 72 if pigmentation_is_stub else severity_to_clarity(pig_tensor),
            "hydration": skin_quality_100,
            "texture": int(
                round(
                    (
                        severity_to_clarity(f(results_c, "sagging_volume"))
                        + severity_to_clarity(f(results_c, "under_eye"))
                        + severity_to_clarity(f(results_c, "hair_health"))
                    )
                    / 3.0
                )
            ),
            "overall_score": overall_kai,
        },
        "modelFeatureScores": {
            "active_acne": active_acne,
            "skin_quality": skin_quality_sev,
            "wrinkle_severity": wrinkle_sev,
            "sagging_volume": sagging,
            "under_eye": f(results_c, "under_eye"),
            "hair_health": f(results_c, "hair_health"),
            "pigmentation_model": None if pigmentation_is_stub else pig_tensor,
        },
        "detected_regions": detected,
        **({"overlayDataUri": overlay_data_uri} if overlay_data_uri else {}),
    }
