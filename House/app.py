# app.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd

from model_loader import load_all_models
from predict_utils import predict_pipeline

# 👇 import cho model ảnh
from image_classifier import load_image_model, predict_image_bytes

app = FastAPI(title="Real Estate Price + Image Moderation API")

# ========== Load mô hình giá 1 lần khi server khởi động ==========
preprocess, dnn, xgb_model, meta = load_all_models()

# ========== Load mô hình ảnh 1 lần khi server khởi động ==========
image_model, image_class_names, image_transform = load_image_model()


# --------- Schema input cho giá nhà ---------
class HouseData(BaseModel):
    Area: float
    Frontage: float
    Access_Road: float
    Floors: float
    Bedrooms: int
    Bathroom: int
    House_direction: str
    Balcony_direction: str
    Legal_status: str
    Furniture: str
    District: str
    City: str


@app.get("/health")
def health():
    return {"status": "ok"}


# --------- API dự đoán giá ---------
@app.post("/predict")
def predict_price(data: HouseData, mode: str = "stack", w: float = 0.3):
    df = pd.DataFrame([data.dict()])
    pred = predict_pipeline(df, preprocess, dnn, xgb_model, meta, mode=mode, w=w)
    return {"predicted_price": float(pred[0]), "mode": mode, "w": w}


# --------- API phân loại ảnh BĐS / spam ---------
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File upload phải là ảnh (image/*).")

    image_bytes = await file.read()

    result = predict_image_bytes(
        image_bytes=image_bytes,
        model=image_model,
        class_names=image_class_names,
        transform=image_transform,
    )

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
