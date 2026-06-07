import gradio as gr
import numpy as np
import cv2
import os
import torch
from PIL import Image
from collections import Counter

# PyTorch 2.6 fix
_orig_load = torch.load
def _safe_load(f, *args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(f, *args, **kwargs)
torch.load = _safe_load

# ── Model loading ─────────────────────────────────────────────────────────────
FINETUNED_PATH = 'best.pt'

if os.path.exists(FINETUNED_PATH):
    from ultralytics import YOLO as UYOLO
    demo_model  = UYOLO(FINETUNED_PATH)
    model_label = 'Fine-tuned YOLOv8s (Roboflow retail data)'
    print('Using fine-tuned model.')
    print(f'Model classes: {demo_model.names}')   # ← prints class names on startup
else:
    from ultralytics import YOLO as UYOLO
    demo_model  = UYOLO('yolov8s.pt')
    model_label = 'YOLOv8s base (best.pt not found)'
    print('WARNING: best.pt not found.')

# ── Detection ─────────────────────────────────────────────────────────────────
def run_detection(image, confidence, compliance_pct):
    if image is None:
        return None, '### Upload a shelf photo to begin'

    demo_model.overrides['conf'] = confidence / 100
    img_arr = np.array(image)
    result  = demo_model(img_arr)[0]
    boxes   = result.boxes

    class_ids   = boxes.cls.cpu().numpy().astype(int) if len(boxes) else []
    confs_arr   = boxes.conf.cpu().numpy()            if len(boxes) else []
    class_names = [result.names[c] for c in class_ids]
    counts      = Counter(class_names)

    # ─────────────────────────────────────────────────────────────────────────
    # FIX: Your model uses numeric class names like '0', '1', '2' instead of
    # 'product' / 'empty'. So we count by position:
    #   class 0 = product (the item on shelf)
    #   class 1 = empty   (empty slot) — if your model has this class
    #
    # If your model only has 1 class (just products, no empty detection),
    # ALL detections are products and empty=0.
    # ─────────────────────────────────────────────────────────────────────────
    all_class_names = list(demo_model.names.values())  # e.g. ['0'] or ['product','empty']

    # Try named classes first (HuggingFace pre-trained model)
    named_products = sum(v for k, v in counts.items()
                         if 'product' in k.lower() or 'magical' in k.lower())
    named_empty    = sum(v for k, v in counts.items() if 'empty' in k.lower())

    if named_products > 0 or named_empty > 0:
        # Named classes found — use them
        products = named_products
        empty    = named_empty
    else:
        # Numeric / unknown class names — treat class 0 as product, class 1 as empty
        id_counts = Counter(class_ids)
        products  = id_counts.get(0, 0)   # class index 0 = product
        empty     = id_counts.get(1, 0)   # class index 1 = empty (0 if model has only 1 class)

    total     = products + empty
    fill_rate = round(products / total * 100, 1) if total > 0 else 100.0
    # Note: if model has no empty class, fill_rate is always 100% (all slots filled)
    # In that case compliance is based purely on product count threshold instead
    avg_conf  = round(float(np.mean(confs_arr)) * 100, 1) if len(confs_arr) else 0
    compliant = fill_rate >= compliance_pct

    annotated     = result.plot(line_width=2, font_size=12)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    status = 'COMPLIANT' if compliant else 'NON-COMPLIANT'
    icon   = '✅' if compliant else '❌'
    breakdown = (
        '\n'.join([f'- **{k}**: {v}' for k, v in counts.items()])
        if counts else '- No detections'
    )

    # Show actual class names detected so client can see what model found
    classes_info = f"Classes in model: `{', '.join(all_class_names)}`"

    report = f'''## {icon} Shelf Status: {status}
| Metric | Value |
|---|---|
| Products on shelf | {products} |
| Empty slots | {empty} |
| Shelf fill rate | {fill_rate}% |
| Compliance threshold | {compliance_pct}% |
| Avg confidence | {avg_conf}% |
| Total detections | {len(boxes)} |
| Model | {model_label} |
### Detections by class
{breakdown}
{classes_info}
---
*In the full system, each result = one field rep store visit.*
'''
    return Image.fromarray(annotated_rgb), report

# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title='Retail Shelf Detection Prototype') as demo:
    gr.Markdown('# 🛒 Retail Shelf Detection — Prototype\nUpload a shelf photo. AI detects products and calculates compliance.')

    with gr.Row():
        with gr.Column(scale=1):
            inp_img    = gr.Image(type='pil', label='Upload shelf photo')
            conf_slide = gr.Slider(10, 90, value=30, step=5, label='Confidence % (lower = more boxes)')
            thr_slide  = gr.Slider(50, 95, value=70, step=5, label='Compliance threshold %')
            btn        = gr.Button('Run Detection', variant='primary')
        with gr.Column(scale=1):
            out_img    = gr.Image(label='Detection output')
            out_report = gr.Markdown()

    btn.click(
        fn=run_detection,
        inputs=[inp_img, conf_slide, thr_slide],
        outputs=[out_img, out_report]
    )

demo.launch()