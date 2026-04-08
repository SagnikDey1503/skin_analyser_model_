"""Gradio web interface for face analysis."""

import os
import random
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import yaml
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
    # Use adaptive threshold: mean + 1.5*std to only highlight true detections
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


def get_isgd_samples():
    img_dir = Path("datasets_raw/isgd/Images")
    if not img_dir.exists():
        return []
    imgs = sorted(img_dir.glob("*.jpg"))[:100]
    return [str(p) for p in imgs]


def analyze(image, isgd_path):
    if MODEL is None:
        load_model()

    if image is not None:
        inp = image
    elif isgd_path:
        inp = np.array(Image.open(isgd_path).convert("RGB"))
    else:
        return None, None, "Upload an image or select a sample."

    tensor = preprocess(inp).to(DEVICE)
    with torch.no_grad():
        results = MODEL.predict_all(tensor)

    # Scores HTML
    NO_DATA = {"acne_scars", "pigmentation"}
    html = ['<div style="font-family:Arial,sans-serif;"><h3>Scores (1-5)</h3>']
    for feat in FaceAnalyzer.FEATURE_NAMES:
        if feat in NO_DATA:
            html.append(f'<div style="margin:6px 0;opacity:0.4;"><b>{FEATURE_INFO[feat]}</b>'
                        f'<div style="margin:4px 0;color:#999;font-size:13px;">No dataset available</div></div>')
        else:
            v = results[feat]
            score = v.squeeze().item() if v.numel() == 1 else v[0].item()
            html.append(f'<div style="margin:6px 0;"><b>{FEATURE_INFO[feat]}</b>{severity_bar(score)}</div>')
    html.append('</div>')

    # Annotations
    disp = cv2.resize(inp, (448, 448))
    wrk_mask = results["wrinkle_mask"][0, 0].cpu().numpy()
    acne_obj = results["acne_objectness"][0].cpu().numpy()
    wrk_img = draw_wrinkle_overlay(disp.copy(), wrk_mask)
    acne_img = draw_acne_overlay(disp.copy(), acne_obj)
    combined = np.hstack([wrk_img, acne_img])

    return "\n".join(html), combined, None


def build_app():
    samples = get_isgd_samples()
    with gr.Blocks(title="Face Analysis", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Face Analysis Tool\nUpload a face image or select from ISGD validation set.")
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(label="Upload Face Image", type="numpy")
                sample_dd = gr.Dropdown(choices=[""] + samples, label="Or select ISGD sample", value="")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                scores_html = gr.HTML(label="Scores")
        annot_img = gr.Image(label="Annotations (Left: Wrinkles, Right: Acne)")
        status = gr.Textbox(visible=False)
        btn.click(analyze, [img_in, sample_dd], [scores_html, annot_img, status])
    return app


if __name__ == "__main__":
    load_model()
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=True)
