# Streamlit FAQ chatbot. Runs on any container host, and on Hugging Face Spaces
# (Docker SDK, which expects port 7860 and runs containers as uid 1000).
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
# start. Warm-up needs only the module: faq_core imports torch lazily and
# resolves its data and cache paths when a function is called, not on import,
# so the corpus is not needed until the final COPY.
COPY faq_core.py ./
RUN python -c "import faq_core; faq_core.load_model(); faq_core.load_reranker()"

COPY . .

# Spaces runs containers as uid 1000, so /app and the model cache have to belong
# to that user or the first write to HF_HOME fails at runtime.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app /opt/hf
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=5)"

# .streamlit/config.toml (copied above) already sets headless, so the flags here
# only fix the bind address that the container's port mapping needs.
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0"]
