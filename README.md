# Image Classifier Project

## Overview

This project is an end‑to‑end deep learning image classification system built with PyTorch and FastAPI. It supports training, evaluation, and serving predictions via a REST API, and is containerized with Docker for reproducible deployment.

The pipeline includes:

* Data preprocessing & augmentation
* Model training (PyTorch)
* Evaluation & metrics export
* Inference API (FastAPI)
* Dockerized deployment

---

# Project Structure

```
image-classifier/
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── api.py
│   ├── model.py
│   ├── dataset.py
│   ├── preprocess.py
│   └── utils.py
│
├── model/
│   └── best_model.pth
│
├── results/
│   ├── metrics.json
│   └── plots/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

# How the System Works

## 1️⃣ Data Processing

* Loads dataset images
* Applies transformations (resize, normalize, augmentation)
* Splits into train/validation

## 2️⃣ Training

`train.py`:

* Loads dataset
* Builds CNN model
* Trains for N epochs
* Saves best weights → `model/best_model.pth`

## 3️⃣ Evaluation

`evaluate.py`:

* Loads trained model
* Computes accuracy & metrics
* Saves results → `results/metrics.json`

## 4️⃣ API Serving

`api.py`:

* Loads trained model on startup
* Accepts image via REST endpoint
* Returns predicted class

---

# Environment Variables (.env)

Create `.env` from template:

```bash
cp .env.example .env
```

Example `.env`:

```
API_PORT=8000
MODEL_PATH=/app/model/best_model.pth
DEVICE=cpu
```

---

# Local Run (without Docker)

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python src/train.py
```

## Evaluate

```bash
python src/evaluate.py
```

## Run API

```bash
uvicorn src.api:app --reload
```

API:

```
http://localhost:8000/docs
```

---

# Docker Deployment

## Build Image

```bash
docker compose build
```

## Train inside Docker

```bash
docker compose run --rm api python src/train.py
```

## Evaluate inside Docker

```bash
docker compose run --rm api python src/evaluate.py
```

## Start API

```bash
docker compose up
```

API available at:

```
http://localhost:8000
```

---

# GPU Support

Project automatically detects device:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

For GPU training:

* Install CUDA PyTorch locally
* Or use GPU Docker runtime

---

# Key Features

* Modular ML pipeline
* Reproducible training
* Saved model artifacts
* REST inference API
* Dockerized deployment
* Environment‑driven config

---

# Outputs

## Model

```
model/best_model.pth
```

## Metrics

```
results/metrics.json
```

## Logs

Training loss & accuracy per epoch

---

# Typical Workflow

```
Train → Evaluate → Serve → Predict
```

---

# Common Commands

Train:

```
python src/train.py
```

Evaluate:

```
python src/evaluate.py
```

Docker train:

```
docker compose run --rm api python src/train.py
```

Docker serve:

```
docker compose up
```

---

# Troubleshooting

## Docker build fails on pip install

Cause: insufficient Docker RAM

Fix: Docker Desktop → Resources → Memory ≥ 8GB

## uvicorn not found

Cause: missing requirements install in Docker

Fix: ensure Dockerfile installs requirements.txt

## CUDA not detected

```
torch.cuda.is_available() → False
```

Install CUDA PyTorch build

---

# Tech Stack

* Python
* PyTorch
* Torchvision
* OpenCV
* FastAPI
* Uvicorn
* Docker

---

# Author

Sadanand Kumar
B.Tech Student | ML Engineer Path

---

# License

Educational / Academic Use
