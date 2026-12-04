# Streamlit FAQ chatbot. Runs on any container host, including Hugging Face
# Spaces (Docker SDK, which expects port 7860) and Render/Fly/Cloud Run.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# Dependencies first, so editing code does not invalidate this layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bake both models into the image. Without this the first question pays a
# ~180 MB download (MiniLM + the cross-encoder) and can time out on a cold
# start. The corpus is copied first because loading the reranker does not need
# it, but faq_core reads its default paths at import time.
COPY faq_core.py stony_brook_faqs.json ./
RUN python -c "import faq_core; faq_core.load_model(); faq_core.load_reranker()"

COPY . .

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=5)"

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
