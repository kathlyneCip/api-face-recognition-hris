# Gunakan image Python 3.10 slim yang ringan
FROM python:3.10-slim

# Install system dependencies (WAJIB untuk OpenCV-headless dan DeepFace)
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy file requirements dulu agar cache Docker optimal
COPY requirements.txt .

# Install package Python
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh source code Python (main.py dll)
COPY . .

# Beritahu Docker bahwa aplikasi jalan di port 8000 (sesuai main.py)
EXPOSE 8000

# Command untuk menjalankan server FastAPI menggunakan Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]