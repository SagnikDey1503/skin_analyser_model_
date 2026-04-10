"""Gradio web interface for face analysis."""

from pathlib import Path

# Pydantic v2 + FastAPI can emit JSON Schema with `additionalProperties: true` (bool).
# Gradio 4.44's gradio_client passes that into get_type(), which expects a dict.
import gradio_client.utils as _gradio_client_utils

_orig_json_schema_to_py = _gradio_client_utils._json_schema_to_python_type


def _json_schema_to_python_type(schema, defs):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_py(schema, defs)


_gradio_client_utils._json_schema_to_python_type = _json_schema_to_python_type

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.face_analyzer import FaceAnalyzer
from utils.device import get_device

MODEL = None
DEVICE = None

FEATURE_INFO = {
    "active_acne": "Active Acne",
    "acne_scars": "Acne Scars",
    "skin_quality": "Skin Quality",
    "pigmentation": "Pigmentation",
    "wrinkles": "Wrinkles",
    "sagging_volume": "Sagging & Volume",
    "under_eye": "Under-Eye",
    "hair_health": "Hair Health",
}

SEVERITY_COLORS = {1: "#22c55e", 2: "#84cc16", 3: "#eab308", 4: "#f97316", 5: "#ef4444"}
SEVERITY_LABELS = {1: "Very Mild", 2: "Mild", 3: "Moderate", 4: "Significant", 5: "Severe"}


def load_model():
    global MODEL, DEVICE
    DEVICE = get_device()
    MODEL = FaceAnalyzer(n_isgd_labels=7).to(DEVICE)

    ckpt = Path("checkpoints/face_analyzer_full.pt")
    if ckpt.exists():
        state = torch.load(ckpt, map_location=DEVICE, weights_only=True)
        MODEL.cls_head.load_state_dict(state["cls"])
        MODEL.wrinkle_head.load_state_dict(state["wrinkle"])
        MODEL.acne_head.load_state_dict(state["acne"])
    MODEL.eval()
    print("Model loaded.")


def preprocess(image):
    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.fromarray(image).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")
    return t(img).unsqueeze(0)


def severity_bar(score):
    s = max(1, min(5, round(score)))
    color = SEVERITY_COLORS[s]
    label = SEVERITY_LABELS[s]
    pct = (score - 1) / 4 * 100
    return f"""<div style="margin:4px 0;">
        <div style="background:#e5e7eb;border-radius:4px;overflow:hidden;height:22px;">
            <div style="background:{color};width:{pct:.0f}%;height:100%;border-radius:4px;
                        display:flex;align-items:center;padding-left:6px;min-width:80px;">
                <span style="color:white;font-size:13px;font-weight:bold;">{score:.1f} - {label}</span>
            </div>
        </div>
    </div>"""


def draw_wrinkle_overlay(img, mask):
    overlay = img.copy()
    mask_r = cv2.resize(mask, (img.shape[1], img.shape[0]))
    binary = (mask_r > 0.3).astype(np.uint8)
    overlay[binary == 1, 2] = np.clip(overlay[binary == 1, 2].astype(int) + 100, 0, 255).astype(np.uint8)
    overlay[binary == 1, 0] = np.clip(overlay[binary == 1, 0].astype(int) + 50, 0, 255).astype(np.uint8)
    return overlay


def draw_acne_overlay(img, obj_map):
    overlay = img.copy()
    h, w = overlay.shape[:2]
    gh, gw = obj_map.shape
    threshold = max(0.5, obj_map.mean() + 1.5 * obj_map.std())
    for gy in range(gh):
        for gx in range(gw):
            if obj_map[gy, gx] > threshold:
                cx = int((gx + 0.5) / gw * w)
                cy = int((gy + 0.5) / gh * h)
                conf = (obj_map[gy, gx] - threshold) / max(1 - threshold, 0.01)
                r = int(max(5, conf * 15))
                cv2.circle(overlay, (cx, cy), r, (0, 0, 255), 2)
    return overlay


def draw_combined_overlay(img, wrinkle_mask, acne_obj):
    """Single report image: wrinkle tint + acne circles."""
    return draw_acne_overlay(draw_wrinkle_overlay(img.copy(), wrinkle_mask), acne_obj)


def analyze(image):
    if MODEL is None:
        load_model()

    if image is None:
        return (
            "<p>Upload one front face photo.</p>",
            None,
            "No image",
        )

    inp = image
    tensor = preprocess(inp).to(DEVICE)
    with torch.no_grad():
        results = MODEL.predict_all(tensor)

    NO_DATA = {"acne_scars", "pigmentation"}
    html = [
        '<div style="font-family:system-ui,Segoe UI,sans-serif;max-width:520px;">',
        "<h2>Skin analysis report</h2>",
        "<p style='color:#555;font-size:14px;'>Scores are on a 1–5 scale (model output).</p>",
        "<h3>Scores</h3>",
    ]
    for feat in FaceAnalyzer.FEATURE_NAMES:
        if feat in NO_DATA:
            html.append(
                f'<div style="margin:8px 0;opacity:0.5;"><b>{FEATURE_INFO[feat]}</b>'
                f'<div style="margin:4px 0;color:#888;font-size:13px;">No dataset available</div></div>'
            )
        else:
            v = results[feat]
            score = v.squeeze().item() if v.numel() == 1 else v[0].item()
            html.append(f'<div style="margin:8px 0;"><b>{FEATURE_INFO[feat]}</b>{severity_bar(score)}</div>')
    html.append(
        "<h3 style='margin-top:20px;'>Annotated image</h3>"
        "<p style='font-size:13px;color:#444;'>Warm tint highlights wrinkle-prone regions; "
        "<b style='color:#c00;'>red circles</b> mark acne detections.</p>"
        "</div>"
    )

    disp = cv2.resize(inp, (448, 448))
    wrk_mask = results["wrinkle_mask"][0, 0].cpu().numpy()
    acne_obj = results["acne_objectness"][0].cpu().numpy()
    combined = draw_combined_overlay(disp, wrk_mask, acne_obj)

    return "\n".join(html), combined, None


def build_app():
    with gr.Blocks(title="Face Analysis", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Face Analysis\nUpload **one** clear front-face photo.")
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(label="Face photo", type="numpy")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                scores_html = gr.HTML(label="Report")
        annot_img = gr.Image(label="Annotated findings (wrinkles + acne)")
        status = gr.Textbox(visible=False)
        btn.click(analyze, [img_in], [scores_html, annot_img, status])
    return app


if __name__ == "__main__":
    load_model()
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=True)
