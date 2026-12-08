
import os
import numpy as np
import tensorflow as tf
import gdown

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tlb_r1_v0.1.keras")

GOOGLE_DRIVE_FILE_ID = "15dRDT5OYgdbu0S9Hz4zmllFXyHmn7iiR"

CLASS_NAMES = ["Healthy", "Other Diseases", "TLB"]
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not os.path.exists(MODEL_PATH):
        print("Downloading LeafGuard model from Google Drive...")

        gdown.download(
            id=GOOGLE_DRIVE_FILE_ID,
            output=MODEL_PATH,
            quiet=False
        )

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model download failed.")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("LeafGuard model loaded successfully.")

    yield

    model = None


app = FastAPI(
    title="LeafGuard ML API",
    description="Maize Turcicum Leaf Blight classification",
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

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image"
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

        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )

        image = tf.image.resize(
            image,
            (224, 224),
            antialias=True
        )

        image = tf.cast(
            tf.round(tf.clip_by_value(image, 0, 255)),
            tf.uint8
        )

        image.set_shape((224, 224, 3))

        image = tf.cast(image, tf.float32)
        image = tf.expand_dims(image, axis=0)

        predictions = model.predict(image, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))

        probabilities = {
            CLASS_NAMES[i]: round(float(predictions[i]), 6)
            for i in range(3)
        }

        return {
            "status": "success",
            "predicted_class": CLASS_NAMES[predicted_index],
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
