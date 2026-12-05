"""Central settings for the Cotton Leaf Disease AI project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cotton"      # folder that contains one sub-folder per class
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

SEG_SIZE = 256        # size used for preprocessing + segmentation + handcrafted features
CNN_SIZE = 224        # CNN input size (same as the paper)
SEED = 42
TEST_SIZE = 0.20      # 80 / 20 split (same as the paper)

ML_MODEL_PATH = MODEL_DIR / "ml_model.joblib"
CNN_MODEL_PATH = MODEL_DIR / "cnn_xception.keras"
CLASSES_PATH = MODEL_DIR / "classes.json"
