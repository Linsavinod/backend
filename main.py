from fastapi import FastAPI, UploadFile, File
from transformers import pipeline
import shutil
import os

app = FastAPI()
model = pipeline("audio-classification", model="prithivMLmods/Speech-Emotion-Classification")

@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = model(temp_path)
    os.remove(temp_path)
    return {"emotion": result[0]['label'], "score": result[0]['score']}

@app.get("/")
async def root():
    return {"message": "ChickenTranslator API is running!"}

