import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "model", "image_classifier.pth"))
RESULTS_DIR = os.getenv("RESULTS_DIR", os.path.join(BASE_DIR, "results"))

API_PORT = int(os.getenv("API_PORT", 8000))

BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
EPOCHS = int(os.getenv("EPOCHS", 10))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", 1e-4))

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"