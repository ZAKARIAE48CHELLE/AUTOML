FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
# CPU-only torch first (the default PyPI wheel pulls several GB of CUDA); requirements.txt then sees it installed.
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 torch --index-url https://download.pytorch.org/whl/cpu
# CPU-only torch first (the default PyPI wheel pulls several GB of CUDA); requirements.txt then sees it installed.
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r requirements.txt

COPY app/ ./app

EXPOSE 8002

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]

