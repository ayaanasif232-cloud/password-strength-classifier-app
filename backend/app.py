from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "password_model.joblib"
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

app = FastAPI(title="Password Strength Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LABEL_NAMES = {0: "Weak", 1: "Medium", 2: "Strong"}

_artifact = None


def get_model_artifact():
    global _artifact
    if _artifact is not None:
        return _artifact
    if MODEL_PATH.exists():
        _artifact = joblib.load(MODEL_PATH)
        return _artifact
    raise HTTPException(
        status_code=503,
        detail="Model file password_model.joblib not found. Run 'python train.py' in the project root first.",
    )


class PasswordRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=512)


@app.get("/")
def serve_frontend():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return {"status": "ok", "message": "Password Strength API is running"}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict")
def predict_strength(req: PasswordRequest):
    artifact = get_model_artifact()
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]

    vec = vectorizer.transform([req.password])
    pred_class = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0].tolist()

    tips = []
    if len(req.password) < 12:
        tips.append("Use at least 12-16 characters.")
    if not any(c.isupper() for c in req.password):
        tips.append("Include uppercase letters.")
    if not any(c.isdigit() for c in req.password):
        tips.append("Include numbers.")
    if not any(not c.isalnum() for c in req.password):
        tips.append("Include special symbols.")

    return {
        "strength_code": pred_class,
        "strength_label": LABEL_NAMES[pred_class],
        "probabilities": {
            "weak_0": round(probs[0], 4),
            "medium_1": round(probs[1], 4),
            "strong_2": round(probs[2], 4),
        },
        "security_tips": tips,
    }
