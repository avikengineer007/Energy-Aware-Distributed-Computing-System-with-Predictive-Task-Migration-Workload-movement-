FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY proto/ proto/
COPY src/ src/
COPY scripts/ scripts/

ENV PYTHONPATH=/app
CMD ["python", "-m", "src.agent.node_agent"]
