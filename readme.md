---
title: Retail Shelf Detection
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# 🛒 Retail Shelf Detection — Prototype

**Automated AI-powered product detection and compliance scoring for retail shelves.**

Detect products on retail shelves, count SKUs, identify empty slots, and generate compliance reports using YOLOv8. Built with a Gradio web interface for easy deployment.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Model Information](#model-information)
- [Project Structure](#project-structure)
- [Output](#output)
- [Notebook Guide](#notebook-guide)
- [Advanced Usage](#advanced-usage)

---

## 📝 Overview

This project provides an automated solution for retail shelf compliance monitoring. It uses computer vision (YOLOv8) to:

- **Detect products** on retail shelves in photographs
- **Count items** and identify empty slots
- **Calculate fill rates** and compliance metrics
- **Generate reports** with visual annotations and statistics
- **Support field teams** with mobile-friendly web interface

**Use Cases:**
- Field representatives monitoring shelf compliance in retail stores
- Regional managers tracking product availability
- Automated compliance audits
- Inventory level monitoring

---

## ✨ Features

✅ **Real-time product detection** — Identifies products and empty shelves in uploaded photos
✅ **Compliance scoring** — Calculates shelf fill rate against configurable thresholds
✅ **Confidence metrics** — Shows detection confidence for quality assurance
✅ **Visual annotations** — Bounding boxes overlaid on shelf photos
✅ **Web interface** — Gradio-based UI for easy access via browser
✅ **Flexible models** — Supports both pre-trained and fine-tuned YOLOv8 models
✅ **CSV export** — Results saved to `detection_results.csv`
✅ **Adjustable settings** — Confidence and compliance thresholds configurable per scan

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- GPU is optional (CPU works for single-image inference)

### Step 1: Clone the Repository
```bash
git clone https://github.com/ayushmittal62/retail-shelf-detection.git
cd retail-shelf-detection
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Dependencies:**
- `ultralytics==8.0.43` — YOLOv8 framework
- `opencv-python-headless==4.9.0.80` — Image processing
- `gradio==4.44.0` — Web interface
- `torch` — Deep learning (installed via ultralytics)
- `numpy` — Numerical operations
- `Pillow` — Image handling

---

## ⚡ Quick Start

### Run the Web Interface

```bash
python app.py
```

This launches a Gradio web server. Open your browser to the displayed URL (usually `http://localhost:7860`).

**Steps:**
1. Upload a shelf photo
2. Adjust confidence and compliance thresholds (optional)
3. Click "Run Detection"
4. View results with annotations and compliance report

### Run the Jupyter Notebook

```bash
jupyter notebook retail_prototype.ipynb
```

The notebook provides step-by-step walkthrough with sample images.

---

## 💡 Usage

### Web Interface (Recommended)
1. **Upload Image** — Select a shelf photo
2. **Configure Settings:**
   - **Confidence %** — Detection sensitivity (10-90%). Lower values = more detections
   - **Compliance Threshold %** — Minimum fill rate required (50-95%)
3. **Run Detection** — Click button to analyze
4. **Review Results** — See annotated image and compliance report

### Output Report
The report includes:
```
📊 Shelf Status: [COMPLIANT / NON-COMPLIANT]
├─ Products on shelf: [count]
├─ Empty slots: [count]
├─ Shelf fill rate: [percentage]
├─ Compliance threshold: [percentage]
├─ Avg confidence: [percentage]
└─ Total detections: [count]
```

---

## 🤖 Model Information

### Supported Models

#### Option 1: Pre-trained Model (Default)
- **Name:** `foduucom/product-detection-in-shelf-yolov8`
- **Source:** HuggingFace
- **Training Data:** Real retail shelf images
- **Classes:** 
  - `Magical Products` — Item on shelf
  - `Empty Shelves` — Out-of-stock slot
- **Download Size:** ~22 MB
- **First Run:** Auto-downloads on startup

#### Option 2: Fine-tuned Model
- **File:** `best.pt` (in project root)
- **Framework:** YOLOv8s
- **Training Data:** Roboflow retail dataset
- **Activation:** Automatically used if `best.pt` exists
- **Performance:** Generally better accuracy than pre-trained

### Model Performance
- **Architecture:** YOLOv8 (small variant)
- **Inference Speed:** ~50-100 ms per image (CPU)
- **Memory:** ~200-400 MB
- **Confidence Threshold:** Adjustable (10-90%)

---

## 📁 Project Structure

```
retail-shelf-detection/
├── app.py                          # Main Gradio web interface
├── retail_prototype.ipynb          # Training & demo notebook
├── best.pt                         # Fine-tuned YOLOv8s model (optional)
├── requirements.txt                # Python dependencies
├── detection_results.csv           # Output detection results
├── readme.md                       # This file
├── retail_prototype_guide.html     # HTML guide for deployment
└── README.md                       # Project documentation
```

### Key Files

**app.py** — Gradio-based web interface
- Loads pre-trained or fine-tuned model
- Handles image uploads
- Runs inference
- Generates compliance reports
- PyTorch 2.6 compatibility fixes included

**retail_prototype.ipynb** — Jupyter notebook
- Part 1: Install dependencies
- Part 2: Load pre-trained model
- Part 3: Download sample images
- Part 4: Run detection & generate reports
- Part 5: Fine-tune on Roboflow dataset (advanced)
- Part 6: Launch Gradio demo

**requirements.txt** — Python package dependencies

---

## 📊 Output

### Detection Results CSV
File: `detection_results.csv`

Results are logged with:
- Image filename
- Detection count
- Products detected
- Empty slots
- Fill rate
- Compliance status
- Timestamp

### Visual Output
- **Annotated image** with bounding boxes
- **Confidence scores** on each detection
- **Class labels** (product/empty)
- **Color-coded boxes** for easy identification

---

## 📖 Notebook Guide

### Quick Demo (30 minutes)
Run notebook parts 1-4:
1. Install packages
2. Load pre-trained model
3. Download sample images
4. Run detection & generate reports

### With Fine-tuning (60+ minutes)
Run all notebook sections:
- Includes Roboflow dataset download
- Model training/fine-tuning
- Accuracy comparison
- Deployment setup

### Time Breakdown
| Part | Duration | Purpose |
|------|----------|---------|
| 1 | 3 min | Install packages |
| 2 | 1 min | Load pre-trained model |
| 3 | 2 min | Download samples |
| 4 | 1 min | Run detection |
| 5 | 30-60 min | Fine-tune (optional) |
| 6 | 1 min | Launch web UI |

---

## 🔧 Advanced Usage

### Custom Model Path
Modify `app.py` line 15-16:
```python
FINETUNED_PATH = '/path/to/your/model.pt'
```

### Adjust Confidence Globally
In `app.py`, modify:
```python
demo_model.overrides['conf'] = 0.30  # Default confidence
demo_model.overrides['iou'] = 0.45   # NMS IoU threshold
demo_model.overrides['max_det'] = 500  # Max detections
```

### Export Detections
Results are automatically saved to `detection_results.csv`. Further processing:
```python
import pandas as pd
df = pd.read_csv('detection_results.csv')
print(df.describe())
```

### Batch Processing
Process multiple images (requires code modification):
```python
from pathlib import Path
for img_path in Path('images/').glob('*.jpg'):
    result = demo_model(str(img_path))
    # Process result...
```

---

## 🐛 Troubleshooting

### Model Not Found
```
WARNING: best.pt not found.
Using YOLOv8s base instead.
```
**Solution:** 
- Download fine-tuned model from `/releases`
- Or run notebook Part 5 to train your own
- Or use pre-trained model (will download automatically)

### CUDA/GPU Issues
```
torch.cuda.is_available() returns False
```
**Solution:**
- CPU mode will work fine for single images
- Install CUDA toolkit if GPU is available
- No changes needed to code

### Gradio Port Already in Use
```
Address already in use
```
**Solution:**
```bash
python app.py --server-port 7861
```

### Import Errors
**Solution:**
```bash
pip install --upgrade ultralytics gradio torch
```

---

## 📈 Performance Tips

✅ **Reduce image size** for faster inference
✅ **Lower confidence threshold** for more detections
✅ **Use GPU** for batch processing (3-5x faster)
✅ **Cache model** between requests (already done in app.py)
✅ **Adjust NMS IoU** to reduce duplicate detections

---

## 🔄 Workflow Example

**Day 1: Field Rep**
1. Takes shelf photos with mobile device
2. Uploads to web interface
3. Gets instant compliance score
4. Reports non-compliant shelves to manager

**Day 2: Store Manager**
1. Reviews compliance reports (CSV export)
2. Restocks non-compliant shelves
3. Takes new photos for verification
4. Confirms compliance improvement

---

## 📝 Model Training (Advanced)

To fine-tune on your own dataset:

1. **Prepare dataset** in Roboflow format
2. **Run notebook Part 5**
3. **Export trained model** to `best.pt`
4. **Redeploy** (app.py auto-detects)

See `retail_prototype.ipynb` Part 5 for details.

---

## 🤝 Contributing

Contributions welcome! To improve this project:
1. Test with your own shelf images
2. Report issues with specific photo conditions
3. Suggest UI/UX improvements
4. Share fine-tuned models for specific retailers

---

## 📄 License

This project uses:
- **YOLOv8** — AGPL-3.0 (commercial license available)
- **Gradio** — Apache 2.0
- **OpenCV** — Apache 2.0

Ensure compliance with YOLOv8 licensing for commercial deployments.

---

## 👤 Author

**Ayush Mittal**
- GitHub: [@ayushmittal62](https://github.com/ayushmittal62)
- Repository: [retail-shelf-detection](https://github.com/ayushmittal62/retail-shelf-detection)

---

## 📞 Support

- **Issues:** [GitHub Issues](https://github.com/ayushmittal62/retail-shelf-detection/issues)
- **Discussions:** [GitHub Discussions](https://github.com/ayushmittal62/retail-shelf-detection/discussions)
- **Documentation:** See `retail_prototype.ipynb` for detailed examples

---

## 🔗 Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Gradio Documentation](https://gradio.app/docs/)
- [Roboflow for Dataset Creation](https://roboflow.com/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

**Last Updated:** June 2026
**Status:** Active Development ✅