# 1. Activate it safely
.\nenv\Scripts\activate.ps1

# 2. Install the correct math, image, and server packages
pip install numpy==1.26.4 opencv-python==4.6.0.66 opencv-contrib-python==4.6.0.66 fastapi uvicorn sentence-transformers nltk

# 3. Install the CPU version of Torch to avoid DLL errors
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install the stable Paddle versions
pip install paddlepaddle==2.6.2 paddleocr==2.7.3 -i https://pypi.tuna.tsinghua.edu.cn/simple


## 📋 Overview

**Automated Exam Marking using AI** is a Python-based backend service and processing pipeline engineered to digitize and grade written exam responses automatically. Rather than relying solely on rigid keyword matching, the system pairs computer-vision text extraction (**OpenCV** + **PaddleOCR**) with dense semantic embeddings (**Sentence Transformers** + **NLTK**) to evaluate student responses against reference answers and serve results through a **FastAPI** interface[cite: 3].

### Core Capabilities
* **Document & Image Text Extraction:** Preprocesses scanned or photographed exam sheets with OpenCV and extracts printed or handwritten text via PaddleOCR (`OCR_module.py`).
* **Semantic Grading Engine:** Normalizes extracted text using NLTK and computes semantic similarity scores with Sentence Transformers to assess conceptual accuracy rather than exact wording.
* **RESTful API Delivery:** Exposes the marking workflow over HTTP using FastAPI and Uvicorn (`main.py`) for straightforward integration with front-end portals or LMS tools.
* **Reproducible CPU Environment:** Uses pinned dependency versions (`numpy==1.26.4`, CPU-only PyTorch, and `paddlepaddle==2.6.2`) to ensure reliable execution on standard Windows workstations without GPU/CUDA conflicts[cite: 3].

---

## 🏗️ System Architecture

```text
┌──────────────────────┐
│  Exam Sheet Input    │  (Scanned Image / Document)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   OCR_module.py      │  OpenCV Preprocessing + PaddleOCR (v2.7.3)
└──────────┬───────────┘
           │  Extracted Student Text
           ▼
┌──────────────────────┐
│   NLP & Scoring      │  NLTK Tokenization + Sentence-Transformers Embeddings
└──────────┬───────────┘
           │  Semantic Similarity & Grade Output
           ▼
┌──────────────────────┐
│      main.py         │  FastAPI Endpoints served via Uvicorn
└──────────────────────┘
