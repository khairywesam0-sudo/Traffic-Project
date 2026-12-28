# 🚦 Traffic Light Detection

Detects traffic lights in dashcam images and videos and classifies their visible state (**red / yellow / green**) using a fine-tuned YOLOv8 model, served through a Streamlit app.

**Demo:** _add your Streamlit Community Cloud link here (if deployed)_

## Dataset
- **LISA Traffic Light Dataset** (Kaggle): https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset
- Annotations come as one `frameAnnotationsBOX.csv` per video clip. The original tags were merged into 3 classes:
  `stop*` → **red**, `warning*` → **yellow**, `go*` → **green**.
- Frames were sampled evenly from the clips to keep training fast, and every training frame that contains a yellow light was kept and copied once more (yellow is only about 3% of the boxes). The split is done **per clip** (consecutive video frames are almost identical, so a random frame split would leak):

| Split | Source | Frames | Boxes |
|-------|--------|--------|-------|
| Train | `dayTrain` / `nightTrain` clips | 5,457 (5,948 images with the yellow copies) | 18,458 |
| Validation | held-out `dayTrain` / `nightTrain` clips | 438 | 1,067 |
| Test | official `daySequence*` / `nightSequence*` | 494 | 1,559 |

## Project Structure
```
app.py              # Streamlit app (image + video upload)
model/
  __init__.py
  predict.py        # loads best.pt and exposes inference()
  preprocess.py     # input preprocessing
  best.pt           # exported model weights (YOLOv8s, trained at 960 px)
traffic.ipynb       # EDA, preprocessing, training, evaluation, export (run on Kaggle)
requirements.txt
CONTRIBUTIONS.md
```

## Results
Three experiments with the same data and settings (30 epochs each). The best model is chosen on the validation clips; the numbers below are on the held-out **test sequences**:

| Model | imgsz | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|-------|-------|---------|--------------|-----------|--------|
| YOLOv8n (baseline) | 640 | 0.482 | 0.193 | 0.658 | 0.453 |
| **YOLOv8s (final)** | 960 | **0.573** | **0.283** | 0.719 | **0.540** |
| YOLO11s | 960 | 0.557 | 0.277 | 0.718 | 0.522 |

Per-class AP@0.5 of the final model on the test set: red 0.545, yellow 0.530, green 0.644.

The larger model with a higher input resolution gives the best results, which fits the main difficulty of this task: most traffic lights are very small in the frame. A first run with half the training data reached test mAP@0.5 = 0.554 for the same model, so the extra data and the yellow oversampling helped, mostly for the yellow class (AP@0.5 0.406 → 0.530). The final model is the one saved in `model/best.pt`.

## Run Locally
```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
`model/best.pt` (about 22 MB) is included in the repository.

## Usage
- **Image tab:** upload a JPG/PNG to see the detected lights, their state and confidence.
- **Video tab:** upload a dashcam clip; frames are processed one by one (you can skip frames for speed).
- Sidebar: confidence threshold and inference size. A larger size (960 or 1280) helps with small, distant lights but is slower.

## Limitations
- Yellow lights are rare in the data (about 3% of boxes), so they are the hardest class to detect.
- Very small or distant lights, night glare and heavy rain reduce accuracy.
- The model is trained only on LISA (San Diego dashcams), so it does not generalize to other cameras or countries.
- Overall accuracy is moderate (mAP@0.5:0.95 ≈ 0.28); the model is a learning project, not a safety system.

## Contributions
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
