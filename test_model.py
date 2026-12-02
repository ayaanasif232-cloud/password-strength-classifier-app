from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "password_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError("password_model.joblib not found. Run 'python train.py' first.")

artifact = joblib.load(MODEL_PATH)
vectorizer = artifact["vectorizer"]
model = artifact["model"]

LABEL_NAMES = {0: "Weak", 1: "Medium", 2: "Strong"}

sample_passwords = [
    "123456",
    "password",
    "pass1234",
    "Summer2026!",
    "Tr0ub4dor&3",
    "K9#mP2$vL8@xQ4zN",
]

X_vec = vectorizer.transform(sample_passwords)
preds = model.predict(X_vec)
probs = model.predict_proba(X_vec)

for pw, pred, prob in zip(sample_passwords, preds, probs):
    label = LABEL_NAMES[int(pred)]
    print(
        f"{pw!r:20s} -> {label} ({int(pred)}) | "
        f"probs=[Weak: {prob[0]:.3f}, Medium: {prob[1]:.3f}, Strong: {prob[2]:.3f}]"
    )
