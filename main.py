import os
import re

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

import predict
import train_model as tm

app = FastAPI(title="AgriNav ML API")

# Cross-Origin Resource Sharing (CORS) এনাবল করা
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# গ্লোবাল ভ্যারিয়েবলে মডেল ও NASA ক্যাশ সেভ করে রাখা
risk_model = None
crop_model = None
cache = None  # data/nasa_power_raw.csv (একবারই লোড হবে)


def load_cache():
    """NASA POWER ক্যাশ লোড করে। মেমরি বাঁচাতে সংখ্যার কলাম float32 করা হয়েছে।"""
    if not os.path.exists(tm.RAW_CSV):
        return None
    df = pd.read_csv(tm.RAW_CSV, parse_dates=["date"])
    float_cols = df.select_dtypes(include="float64").columns
    df[float_cols] = df[float_cols].astype("float32")
    return df


@app.on_event("startup")
def load_models_on_startup():
    global risk_model, crop_model, cache
    try:
        risk_model, crop_model = predict.load_models()
        print("ML Models loaded successfully!")
    except Exception as e:
        print(f"Failed to load models: {e}")

    try:
        cache = load_cache()
        if cache is None:
            print("Warning: NASA cache not found. Climatology outlook will be unavailable.")
        else:
            print(f"NASA cache loaded: {len(cache)} rows, "
                  f"{cache['date'].min().date()} -> {cache['date'].max().date()}")
    except Exception as e:
        cache = None
        print(f"Failed to load NASA cache: {e}")


class PredictionInput(BaseModel):
    district: str
    date: str  # ফরম্যাট: YYYYMMDD (উদাহরণ: "20260601"); YYYY-MM-DD দিলেও চলবে

    @field_validator("date")
    @classmethod
    def normalize_date(cls, v: str) -> str:
        v = v.strip().replace("-", "")
        if not re.fullmatch(r"\d{8}", v):
            raise ValueError("date must be YYYYMMDD, e.g. 20260601")
        try:
            pd.to_datetime(v, format="%Y%m%d")
        except Exception:
            raise ValueError("date is not a valid calendar date")
        return v


@app.get("/")
def home():
    return {"status": "AgriNav ML API is online"}


@app.get("/health")
def health():
    return {
        "models_loaded": risk_model is not None and crop_model is not None,
        "cache_loaded": cache is not None,
        "cache_range": (
            [str(cache["date"].min().date()), str(cache["date"].max().date())]
            if cache is not None else None
        ),
    }


@app.post("/predict")
def get_prediction(payload: PredictionInput):
    if risk_model is None or crop_model is None:
        raise HTTPException(status_code=500, detail="Models are not loaded on server.")

    try:
        # আসল NASA মান পাওয়া গেলে "actual", না পেলে ২০২০–২০২৫ জলবায়ু গড় ("climatology")
        return predict.predict_any(
            payload.district, payload.date, risk_model, crop_model, cache=cache
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
