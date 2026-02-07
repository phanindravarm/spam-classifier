import pickle
from pathlib import Path

PARENT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PARENT_DIR/"models"

with open(MODEL_DIR / "model.pkl", "rb") as f:
    model = pickle.load(f)

with open(MODEL_DIR / "tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)


def predict_spam(message : str):
    from app.preprocessing import clean_text

    cleaned_message = clean_text(message)

    x = tfidf.transform([cleaned_message])

    prediction = model.predict(x)[0]
    
    label = "spam" if prediction == 1 else "ham"

    return label
