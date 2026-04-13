FROM python:3.10-slim

# System dependencies for OpenCV + PyTorch
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxrender1 libxext6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

# Create models directory
RUN mkdir -p models data

EXPOSE 7860

ENV PORT=7860
ENV DEBUG=false

# For HuggingFace Spaces: use gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", \
     "--timeout", "120", "app:server"]
