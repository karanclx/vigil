from fastapi import FastAPI, UploadFile, File
import shutil
import os

from app.pipeline.pipeline import VisionLLMPipeline

app = FastAPI()

pipeline = VisionLLMPipeline()


@app.get("/")
def home():
    return {"message": "Vision LLM API is running"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # save uploaded file temporarily
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # run pipeline
    result = pipeline.run(file_path)

    # delete temp file
    os.remove(file_path)

    return result