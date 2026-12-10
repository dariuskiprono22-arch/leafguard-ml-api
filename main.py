
import os
import io
import numpy as np

from PIL import Image
from ai_edge_litert.interpreter import Interpreter

from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tlb_r1_v0.1_dynamic.tflite")

CLASS_NAMES = ["Healthy", "Other Diseases", "TLB"]

interpreter = None
input_details = None
output_details = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global interpreter, input_details, output_details

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("TFLite model file not found.")

    print("Loading LeafGuard TFLite model...")

    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("LeafGuard TFLite model loaded successfully.")

    yield

    interpreter = None


app = FastAPI(
    title="LeafGuard ML API",
    description="Maize Turcicum Leaf Blight classification",
    version="2.0.0",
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
        "model_loaded": interpreter is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if interpreter is None:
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

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        interpreter.set_tensor(
            input_details[0]["index"],
            image_array
        )

        interpreter.invoke()

        predictions = interpreter.get_tensor(
            output_details[0]["index"]
        )[0]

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
