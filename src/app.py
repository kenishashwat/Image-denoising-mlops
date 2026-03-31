import os
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from tensorflow.keras.models import load_model
from PIL import Image
import shutil

from src.utils import preprocess_uploaded_image, save_output_image

app = FastAPI(title="Image Denoising API", version="1.0")

MODEL_PATH = "saved_model/denoising_autoencoder.keras"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = load_model(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "Image Denoising Autoencoder API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        input_path = os.path.join(OUTPUT_DIR, "uploaded_input.png")
        output_path = os.path.join(OUTPUT_DIR, "denoised_output.png")

        # Save uploaded file
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Open and preprocess
        image = Image.open(input_path)
        processed = preprocess_uploaded_image(image)

        # Predict
        denoised = model.predict(processed)

        # Save output
        save_output_image(denoised, output_path)

        return FileResponse(output_path, media_type="image/png", filename="denoised_output.png")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)