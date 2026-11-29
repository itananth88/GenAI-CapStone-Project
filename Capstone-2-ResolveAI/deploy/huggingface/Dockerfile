# ResolveAI on Hugging Face Spaces (free CPU Space, Docker SDK). One container: API (internal :8000) + Gradio desk (:7860).
# LLMs: Groq free tier. Embeddings: fastembed on CPU (no Ollama in the cloud). No credit card required.
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt requirements-ui.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ui.txt
COPY resolveai ./resolveai
COPY knowledge ./knowledge
COPY ui ./ui
COPY deploy/huggingface/start.sh ./start.sh
RUN mkdir -p /app/storage && chown -R user:user /app && chmod +x start.sh
USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1 \
    RESOLVE_SMALL_PROVIDER=groq RESOLVE_SMALL_MODEL=llama-3.1-8b-instant \
    RESOLVE_STRONG_PROVIDER=groq RESOLVE_STRONG_MODEL=llama-3.3-70b-versatile \
    RESOLVE_EMBED_PROVIDER=fastembed RESOLVE_API_URL=http://127.0.0.1:8000 \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_ANALYTICS_ENABLED=False \
    CREWAI_TELEMETRY_OPT_OUT=true CREWAI_TRACING_ENABLED=false
EXPOSE 7860
CMD ["./start.sh"]
