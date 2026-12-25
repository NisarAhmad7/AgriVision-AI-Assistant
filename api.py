
import os
import logging
import torch

from pathlib import Path
from functools import lru_cache
from io import BytesIO

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from torchvision import transforms

from src.model import PlantCNN
from src.llm import explain_disease


# Logging Configuration
ROOT_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    filename=ROOT_DIR / "api_log.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = ROOT_DIR / "models" / "plant_cnn.pth"

DATASET_DIR = Path(
    os.getenv(
        "PLANT_DATASET_DIR",
        str(ROOT_DIR / "dataset" / "color")
    )
)

NUM_CLASSES = 38
IMG_SIZE = (128, 128)


# FastAPI Application
app = FastAPI(
    title="AgriVision AI Assistant API",
    description="Plant disease detection and AI-powered agricultural assistance.",
    version="1.0.0"
)


# Image Transformation
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])


# Load Class Names
@lru_cache(maxsize=1)
def get_class_names():

    logger.info("Loading dataset class names.")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    class_names = sorted([
        folder.name
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    ])

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(class_names)}."
        )

    logger.info(
        "Successfully loaded %d class names.",
        len(class_names)
    )

    return class_names


# Load Trained Model
@lru_cache(maxsize=1)
def load_model():

    logger.info("Loading trained CNN model.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = PlantCNN(num_classes=NUM_CLASSES)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    logger.info(
        "CNN model loaded successfully on %s.",
        DEVICE
    )

    return model


# Prediction Endpoint
@app.post("/predict")
def predict(file: UploadFile = File(...)):

    logger.info(
        "Received image prediction request: %s",
        file.filename
    )

    allowed_types = [
        "image/jpeg",
        "image/png"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, and PNG images are supported."
        )

    try:

        image_bytes = file.file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image_tensor = transform(image)

        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        model = load_model()

        class_names = get_class_names()

        with torch.inference_mode():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_class = torch.max(
                probabilities,
                dim=1
            )

        predicted_index = predicted_class.item()

        predicted_name = class_names[predicted_index]

        confidence_score = confidence.item() * 100

        logger.info(
            "Prediction completed: %s | Confidence: %.2f%%",
            predicted_name,
            confidence_score
        )

        return {
            "success": True,
            "filename": file.filename,
            "prediction": predicted_name,
            "confidence": round(confidence_score, 2),
            "device": str(DEVICE)
        }

    except HTTPException:
        raise

    except UnidentifiedImageError:

        logger.exception("Invalid image file.")

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )

    except Exception as e:

        logger.exception("Image prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to process image: {str(e)}"
        )

    finally:
        file.file.close()


# LLM Request Schema
class ChatRequest(BaseModel):

    prediction: str
    question: str


# AI Assistant Endpoint
@app.post("/ask")
def ask_ai(request: ChatRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    logger.info(
        "Received AI explanation request for: %s",
        request.prediction
    )

    try:

        answer = explain_disease(
            request.prediction,
            request.question
        )

        logger.info(
            "AI explanation generated successfully."
        )

        return {
            "success": True,
            "prediction": request.prediction,
            "question": request.question,
            "answer": answer
        }

    except Exception as e:

        logger.exception(
            "AI explanation request failed."
        )

        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate AI explanation: {str(e)}"
        )


# Health Check Endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "AgriVision AI Assistant",
        "device": str(DEVICE)
    }


# Home Endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to AgriVision AI Assistant API",
        "docs": "/docs",
        "health": "/health"
    }
