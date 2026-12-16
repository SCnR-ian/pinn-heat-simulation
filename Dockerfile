FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY results/hard_focused.pt results/hard_focused.pt
ENV PYTHONPATH=/app/src PINN_MODEL=/app/results/hard_focused.pt
EXPOSE 8000
CMD ["uvicorn", "pinnheat.api:app", "--host", "0.0.0.0", "--port", "8000"]
