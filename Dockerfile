FROM python:3.11-slim

# prevent python cache + logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# system libs for opencv / torch
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# # install python deps
COPY requirements.txt .
RUN pip install --no-cache-di -r requirements.txt

# copy source
COPY src ./src

# copy configs (if used)
COPY .env .env

# default → training
CMD ["uvicorn", "src/api:app", "--host", "0.0.0.0", "--port", "8000"]

