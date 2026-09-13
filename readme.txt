# 1. Activate it safely
.\nenv\Scripts\activate.ps1

# 2. Install the correct math, image, and server packages
pip install numpy==1.26.4 opencv-python==4.6.0.66 opencv-contrib-python==4.6.0.66 fastapi uvicorn sentence-transformers nltk

# 3. Install the CPU version of Torch to avoid DLL errors
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install the stable Paddle versions
pip install paddlepaddle==2.6.2 paddleocr==2.7.3 -i https://pypi.tuna.tsinghua.edu.cn/simple