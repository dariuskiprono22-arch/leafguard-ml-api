
import os
import io

import numpy as np
import tensorflow as tf

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager


# Model configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tlb_r1_v0.1.keras")

CLASS_NAMES = [
    "Healthy",
    "Other Diseases",
    "TLB"
]

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("LeafGuard ML model loaded successfully.")

    yield

    model = None


app = FastAPI(
    title="LeafGuard ML API",
    description="Three-class maize leaf disease classification API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "service": "LeafGuard ML API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty image file"
            )

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be smaller than 10 MB"
            )

        # Decode image and convert to RGB
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

        # Resize to model input dimensions
        image = tf.image.resize(
            np.array(image),
            [224, 224],
            antialias=True
        )

        # Convert to float32 without dividing by 255
        image = tf.cast(image, tf.float32)

        # Add batch dimension
        image = tf.expand_dims(image, axis=0)

        # Run model prediction
        predictions = model.predict(image, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]

        probabilities = {
            CLASS_NAMES[i]: round(float(predictions[i]), 6)
            for i in range(len(CLASS_NAMES))
        }

        return {
            "status": "success",
            "predicted_class": predicted_class,
            "probabilities": probabilities,
            "tlb_probability": round(
                float(predictions[2]), 6
            )
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )
