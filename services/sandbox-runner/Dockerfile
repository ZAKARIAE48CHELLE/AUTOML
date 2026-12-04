FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-components.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-components.txt \
 && useradd --system --uid 10001 --no-create-home sandbox
COPY app/ ./app
USER 10001
EXPOSE 8006
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8006"]
