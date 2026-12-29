from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "SMSSPAMCOLLECTION.csv"

# Data storage paths
INTERIM_DATA_PATH = BASE_DIR / "data" / "interim"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed"

# Model storage path
MODEL_PATH = BASE_DIR / "models"