from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "password_model.joblib"
DATA_PATH = BASE_DIR / "data.csv"


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        on_bad_lines="skip",
        engine="python",
        dtype={"password": str},
    )
    df = df.dropna(subset=["password", "strength"]).copy()
    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    df = df.dropna(subset=["strength"]).copy()
    df["strength"] = df["strength"].astype(int)
    return df[df["strength"].isin([0, 1, 2])].copy()


def train_and_save(csv_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Place data.csv in {BASE_DIR}.")

    df = load_and_clean(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["password"],
        df["strength"],
        test_size=0.20,
        random_state=42,
        stratify=df["strength"],
    )

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print("Test Accuracy:", round(acc, 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=4))

    artifact = {"vectorizer": vectorizer, "model": model}
    joblib.dump(artifact, model_path)
    print(f"Saved trained model to {model_path}")
    return artifact


if __name__ == "__main__":
    train_and_save()
