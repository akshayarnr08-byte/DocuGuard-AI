# DocuGuard AI – Intelligent Document Tampering Detection System

## 1. Project Title
**DocuGuard AI – Intelligent Document Tampering Detection System**

## 2. Project Overview
DocuGuard AI is an end-to-end computer vision and machine learning screening prototype designed to analyze uploaded document images (`JPG`, `JPEG`, `PNG`) for potential visual manipulation indicators. It combines classical image-forensics signals—Error Level Analysis (ELA), OpenCV ORB copy-move matching, spatial noise analysis, and image quality checks—with a supervised Random Forest classifier trained on a synthetic document dataset, presented through a clean dark-blue and white Streamlit dashboard with downloadable PDF reports.

## 3. Problem Statement
Digital documents such as invoices, certificates, and application forms are easily altered using common image-editing tools (e.g., pasting modified text regions, duplicating signatures/stamps, or locally adjusting brightness). Manual inspection often misses subtle pixel-level inconsistencies. There is a need for an accessible, transparent forensic screening tool that surfaces compression anomalies, duplicated visual patterns, and noise discontinuities to guide further human review.

## 4. Objectives
- Build a modular, reproducible Python image-forensics and ML screening pipeline.
- Detect indicators of altered text regions, copy-move manipulation, inconsistent JPEG compression, and abnormal local noise patterns.
- Prevent data leakage by splitting synthetic document templates into independent training and testing pools before creating manipulated variants.
- Present clear visual evidence (ELA heatmaps, ORB match overlays, extracted features) and exportable PDF screening reports through an intuitive Streamlit UI.
- Communicate system limitations honestly without falsely claiming that a screening score proves fraud or legal authenticity.

## 5. Key Features
- **Document Upload & Validation:** Supports `JPG`, `JPEG`, and `PNG` up to 10 MB with corrupted-file handling, EXIF orientation correction, and clear/replace controls.
- **Image Preprocessing & Quality Analysis:** Standardized `512×512` resizing, grayscale conversion, normalization, Laplacian sharpness, brightness/contrast stats, and high-pass spatial noise analysis.
- **Error Level Analysis (ELA):** JPEG recompression (quality 90) with side-by-side comparison, Inferno heatmap, amplified difference view, and highlighted high-ELA bounding boxes.
- **Copy-Move Detection:** Heuristic OpenCV ORB keypoint self-matching with spatial-shift filtering and displacement-vector coherence checks.
- **Synthetic Dataset & Random Forest Classifier:** Template-isolated synthetic generator (`scripts/generate_dataset.py`) and Scikit-learn Random Forest pipeline (`modules/model_training.py`) saved via Joblib.
- **Interactive Dashboard & PDF Export:** Four-page Streamlit dashboard (*Home*, *Document Analysis*, *Model Performance*, *About Project*) plus in-memory ReportLab PDF report generation.

## 6. Technology Stack
- **Language:** Python 3.11+ (verified on Python 3.13)
- **Frontend:** Streamlit
- **Computer Vision:** OpenCV (`opencv-python-headless`), Pillow
- **Numerical & Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Matplotlib
- **PDF Reporting:** ReportLab
- **Testing:** Pytest

## 7. System Architecture

```text
Uploaded Document (JPG / JPEG / PNG)
        │
        ▼
[1. Validation & Preprocessing] ──► Sharpness, Exposure, Noise Residual & Block Stats
        │
        ├──► [2. Error Level Analysis (ELA)] ──► JPEG Q90 Recompression Diff & Heatmap
        │
        ├──► [3. Copy-Move Screening (ORB)] ──► Non-local Keypoint & Coherent Shift Matches
        │
        ▼
[4. Shared Feature Extraction (16 Features)]
        │
        ▼
[5. Random Forest Classifier (Joblib)] ──► Screening Label + Synthetic Suspiciousness Score
        │
        ▼
[6. Streamlit Dashboard & ReportLab PDF Export]
```

## 8. Folder Structure

```text
DocuGuard-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── config.py
│
├── .streamlit/
│   └── config.toml
│
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── ela_analysis.py
│   ├── copy_move_detection.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── prediction.py
│   └── report_generator.py
│
├── dataset/
│   └── README.md
│
├── models/
│   └── README.md
│
├── scripts/
│   └── generate_dataset.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_ela.py
│   ├── test_features.py
│   └── test_prediction.py
│
└── assets/
    └── README.md
```

## 9. Installation Instructions (Windows PowerShell)

Open PowerShell inside the `DocuGuard-AI` project folder:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt
```

*(If PowerShell blocks script activation, you can run commands directly using `.\.venv\Scripts\python.exe` instead of activating.)*

## 10. Dataset Generation Instructions

Generate the template-isolated synthetic dataset (120 independent templates × 4 variants = 480 samples) and extract the 16 forensic features:

```powershell
python scripts/generate_dataset.py
```

Outputs are saved locally to `dataset/images/`, `dataset/dataset_manifest.csv`, and `dataset/forensic_features.csv`.

## 11. Model Training Instructions

Train the Random Forest classifier on the training split and evaluate on the held-out test templates:

```powershell
python -m modules.model_training
```

This saves the trained classifier to `models/docuguard_rf_model.joblib` and actual evaluation metrics to `models/model_metrics.json`.

## 12. Application Execution Instructions

Launch the Streamlit web application:

```powershell
streamlit run app.py
```

Then open the local URL printed in the terminal (typically `http://localhost:8501`) in your browser.

## 13. Testing Instructions

Run the automated test suite with `pytest`:

```powershell
python -m pytest -v
```

## 14. Screenshots

> Place screenshots captured from your local run inside `assets/` and update the links below.

- **Home Dashboard:** `![Home Dashboard](assets/screenshot_home.png)` *(placeholder)*
- **Document Analysis & ELA View:** `![Document Analysis](assets/screenshot_analysis.png)` *(placeholder)*
- **Copy-Move & Feature Table:** `![Copy-Move Detection](assets/screenshot_copymove.png)` *(placeholder)*
- **Model Performance Page:** `![Model Performance](assets/screenshot_performance.png)` *(placeholder)*

## 15. Limitations
- **Synthetic Training Data:** The Random Forest classifier is trained on synthetic document templates and simulated manipulations rather than real-world forged documents.
- **Unrelated Compression Effects:** Messaging apps, scanner drivers, PNG-to-JPEG conversions, and legitimate document re-saves can trigger high ELA values.
- **Heuristic Copy-Move False Positives:** Repeating fonts, checkboxes, form borders, and logos in authentic documents can match under ORB keypoint comparison.
- **Not Calibrated for Legal Probability:** The 0–100 suspiciousness score reflects synthetic-data classification confidence and is not a calibrated real-world forgery probability.

## 16. Future Enhancements
- Fine-tuning on curated public document forensics datasets when legally permitted.
- Adding deep-learning localization models (e.g., noiseprint / ManTra-Net style segmentation) alongside classical ELA and ORB signals.
- Integrating PDF page rasterization and EXIF/XMP metadata inspection.
- Supporting batch document screening and multi-page PDF reports.

## 17. Disclaimer
**DocuGuard AI is an educational forensic screening prototype, not a legally conclusive document-authentication system.** A high suspiciousness score, highlighted ELA region, or ORB match count is an investigative indicator only and **never proves fraud or forgery**. Likewise, a low score does not guarantee authenticity.
