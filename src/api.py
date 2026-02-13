import torch
import io
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import models, transforms, datasets
from config import *
import os

app = FastAPI()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def load_model():
    dataset = datasets.ImageFolder(TRAIN_DIR)
    model = models.resnet50()
    model.fc = torch.nn.Linear(model.fc.in_features, len(dataset.classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model, dataset.classes

model, class_names = load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except:
        raise HTTPException(status_code=422, detail="Invalid image file.")

    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return {
        "predicted_class": class_names[predicted.item()],
        "confidence": float(confidence.item())
    }