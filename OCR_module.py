# -*- coding: utf-8 -*-
"""
OCR Module for Flask Integration
"""

import os
import cv2
import re
import string
import unicodedata
import numpy as np

from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont


import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

from sentence_transformers import SentenceTransformer, util

import paddle

# -------------------------------
# INITIAL SETUP (RUN ONCE)
# -------------------------------
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # To prevent the DLL collision

# Fix for PaddleOCR/NumPy compatibility
if not hasattr(np, 'sctypes'):
    np.sctypes = {'int': [np.int8, np.int16, np.int32, np.int64], 
                  'uint': [np.uint8, np.uint16, np.uint32, np.uint64], 
                  'float': [np.float16, np.float32, np.float64], 
                  'complex': [np.complex64, np.complex128], 
                  'others': [bool, object, str, bytes]}

# Download required NLTK data
def download_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except:
        nltk.download('punkt')

    try:
        nltk.data.find('corpora/stopwords')
    except:
        nltk.download('stopwords')

    try:
        nltk.data.find('corpora/wordnet')
    except:
        nltk.download('wordnet')


download_nltk()
nltk.download('punkt_tab')


# Force disable PIR if on a 3.x version to avoid API mismatches
if hasattr(paddle, 'enable_static'):
    paddle.enable_static()



ocr_model = PaddleOCR(
    use_angle_cls=True,      # Changed from use_textline_orientation for better compatibility
    lang='en',
    det_db_thresh=0.3,       # Corrected parameter name for detection threshold
    det_db_unclip_ratio=2.0, # Corrected parameter name
    #use_gpu=False,           # Explicitly set to False for CPU
    enable_mkldnn=False ,     # This often fixes the 'set_optimization_level' error on Windows,
    show_log=False
)

similarity_model = SentenceTransformer('all-mpnet-base-v2')


# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    return scaled


# -------------------------------
# OCR FUNCTION
# -------------------------------

def run_ocr(image_path, save_folder="uploads"):
    extracted_text = ""

    # Use .ocr() instead of .predict()
    # cls=True enables the angle classification (if you set use_angle_cls=True)
    #result = ocr_model.ocr(image_path, cls=True)
    result = ocr_model.ocr(image_path, det=True, rec=True, cls=True)
    #result = ocr_model.ocr(image_path)

    image = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()



        # PaddleOCR returns a list of pages, each page is a list of results
    if result is not None:
        for line in result:
            for res in line:
                # Structure: [ [ [x1,y1], [x2,y2], [x3,y3], [x4,y4] ], (text, confidence) ]
                box = res[0]
                text = res[1][0]
                score = res[1][1]

                if score > 0.5:
                    extracted_text += text + " "

                    # Prepare box points for drawing
                    box_points = [tuple(map(int, point)) for point in box]

                    # Draw on image
                    draw.polygon(box_points, outline="red", width=3)
                    draw.text(
                        (box_points[0][0], box_points[0][1] - 20),
                        text,
                        fill="blue",
                        font=font
                    )

    # Save annotated image
    filename = os.path.basename(image_path)
    result_path = os.path.join(save_folder, "result_" + filename)
    image.save(result_path)

    return extracted_text.strip(), result_path




# -------------------------------
# TEXT CLEANING
# -------------------------------
def clean_text(text):
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Normalize unicode
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')

    # Remove non-ASCII
    text = re.sub(r'[^\x00-\x7F]+', '', text)

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords
    #stop_words = set(stopwords.words('english'))
    #tokens = [w for w in tokens if w not in stop_words]

    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return " ".join(tokens)


# -------------------------------
# SEMANTIC SIMILARITY
# -------------------------------
def compare_similarity(text1, text2):
    sentences1 = sent_tokenize(text1)
    sentences2 = sent_tokenize(text2)

    if not sentences1 or not sentences2:
        return "No comparable sentences."

    emb1 = similarity_model.encode(sentences1, convert_to_tensor=True)
    emb2 = similarity_model.encode(sentences2, convert_to_tensor=True)

    results = []

    for i, s1_vec in enumerate(emb1):
        scores = util.cos_sim(s1_vec, emb2)
        best_score = scores.max().item()
        percentage = round(best_score * 100, 2)

        results.append({
            "sentence": sentences1[i],
            "similarity": percentage
        })

    return results


# -------------------------------
# MAIN PIPELINE FUNCTION
# -------------------------------
from rouge_score import rouge_scorer

def process_image(image_path, reference_text=None):
    raw_text, result_image = run_ocr(image_path)

    cleaned = clean_text(raw_text)

    similarity = None
    if reference_text:
        similarity = compare_similarity(cleaned, reference_text)
        scorer = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=True)
        scores = scorer.score(reference_text, cleaned)
        print("ROUGE-2 Precision:", scores['rouge2'].precision)
        print("ROUGE-2 Recall:", scores['rouge2'].recall)
        print("ROUGE-2 F1 Score:", scores['rouge2'].fmeasure)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "result_image": result_image,
        "similarity": similarity
    }


