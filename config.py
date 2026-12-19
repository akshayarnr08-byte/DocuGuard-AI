"""Central configuration for DocuGuard AI."""

from pathlib import Path

PROJECT_NAME = "DocuGuard AI"
PROJECT_SUBTITLE = "Intelligent Document Tampering Detection System"
PROJECT_VERSION = "1.0.0"

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
SYNTHETIC_IMAGES_DIR = DATASET_DIR / "images"
DATASET_METADATA_PATH = DATASET_DIR / "dataset_manifest.csv"
DATASET_FEATURES_PATH = DATASET_DIR / "forensic_features.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "docuguard_rf_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

ASSETS_DIR = BASE_DIR / "assets"

# Upload validation
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Image processing & forensic parameters
ANALYSIS_SIZE = (512, 512)
ELA_JPEG_QUALITY = 90
ELA_VISUAL_SCALE = 15
ELA_HIGHLIGHT_PERCENTILE = 95

# Copy-move (ORB) parameters
ORB_MAX_FEATURES = 1000
COPY_MOVE_DISTANCE_THRESHOLD = 45.0
COPY_MOVE_MIN_SPATIAL_SHIFT = 25.0
COPY_MOVE_MAX_DISPLAY_MATCHES = 40
COPY_MOVE_SUSPICIOUS_THRESHOLD = 10

# Synthetic dataset & ML parameters
RANDOM_SEED = 42
NUM_SYNTHETIC_TEMPLATES = 120
TRAIN_TEMPLATE_RATIO = 0.8
DECISION_THRESHOLD = 0.50

# Standard result labels (screening-oriented, never definitive fraud claims)
LABEL_NO_STRONG_INDICATORS = "No strong manipulation indicators detected"
LABEL_POTENTIAL_INDICATORS = "Potential manipulation indicators detected"

DISCLAIMER_TEXT = (
    "DocuGuard AI is an educational forensic screening prototype trained on synthetic "
    "document imagery. A high suspiciousness score or highlighted forensic region is an "
    "investigative indicator only and does NOT constitute legal proof of fraud, forgery, "
    "or authenticity. Compression history, scanning artifacts, camera noise, and normal "
    "document editing can all influence forensic signals."
)
