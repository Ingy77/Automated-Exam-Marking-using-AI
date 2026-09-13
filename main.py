from fastapi import FastAPI
import uvicorn

# # 1. Define your routes first
# @app.get("/")
# async def root():
#     return {"message": "Hello from FastAPI in VS 2022!"}


import os
import shutil
from fastapi import FastAPI, Request, File, UploadFile, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from sentence_transformers import SentenceTransformer

# 5. NOW import your module
from OCR_module import process_image


import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend


# 2. Prevent Torch/Paddle Math collisions
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Disable oneDNN to prevent the PIR/Attribute errors you saw earlier
os.environ['FLAGS_use_onednn'] = '0'
# Ensure Paddle doesn't try to use the 3.0 PIR engine if any leftovers exist
os.environ['FLAGS_enable_pir_api'] = '0'

import numpy as np
if not hasattr(np, 'sctypes'):
    np.sctypes = {'int': [np.int8, np.int16, np.int32, np.int64], 
                  'uint': [np.uint8, np.uint16, np.uint32, np.uint64], 
                  'float': [np.float16, np.float32, np.float64], 
                  'others': [bool, object, str, bytes]}

# 4. Import Torch BEFORE PaddleOCR
try:
    import torch
    print("Torch loaded successfully")
except Exception as e:
    print(f"Torch load warning: {e}")


    
app = FastAPI()


# Setup folders
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Mount the uploads folder so it's accessible via URL
#app.mount("/uploads", StaticFiles(directory=UPLOAD_FOLDER), name="uploads")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Setup templates
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def index_get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/", response_class=HTMLResponse)
async def index_post(
    request: Request, 
    image: UploadFile = File(...), 
    reference_text: str = Form("")
):
    # Save the uploaded file
    file_path = os.path.join(UPLOAD_FOLDER, image.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # Run OCR + similarity
    # If process_image is a heavy CPU task, you could wrap it in run_in_threadpool
    result = process_image(file_path, reference_text)

    # Logic extraction
    extracted_image = result.get("result_image")
    cleaned_text = result.get("cleaned_text")
    similarity = result.get("similarity")
    feedback = None

    # Fix: Ensure similarity is a list and not empty or a raw error string
    if isinstance(similarity, list) and len(similarity) > 0:
        avg_score = sum([s["similarity"] for s in similarity]) / len(similarity)
        if avg_score > 80:
            feedback = f"Excellent match ✅ ({avg_score:.2f}%)"
        elif avg_score > 50:
            feedback = f"Moderate match ⚠️ ({avg_score:.2f}%)"
        else:
            feedback = f"Low similarity ❌ ({avg_score:.2f}%)"
    else:
        # Fallback if no text matched or if compare_similarity returned a string message
        feedback = f"Could not compute similarity 🚫 ({similarity if isinstance(similarity, str) else 'No text found'})"

    return templates.TemplateResponse("index.html", {
        "request": request,
        "result": result,
        "image": extracted_image,
        "feedback": feedback,
        "cleaned_text": cleaned_text
    })
@app.get("/")
async def root():
    return {"message": "FastAPI is running!"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

   

    