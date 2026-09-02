from flask import Flask, render_template, request, jsonify
import os, re, json, joblib, pandas as pd
from datetime import datetime

app = Flask(__name__)
MODEL_PATH = "models/fake_news_pipeline.pkl"
META_PATH = "models/metadata.json"
pipeline = None
metadata = {"model": "Not trained", "accuracy": None, "precision": None, "recall": None, "f1": None}

def clean_text(text):
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_model():
    global pipeline, metadata
    if os.path.exists(MODEL_PATH):
        pipeline = joblib.load(MODEL_PATH)
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

def predict_text(text):
    if pipeline is None:
        raise RuntimeError("Model not trained. Run: python train_model.py")
    cleaned = clean_text(text)
    pred = int(pipeline.predict([cleaned])[0])
    proba = pipeline.predict_proba([cleaned])[0]
    fake_prob, real_prob = float(proba[1]), float(proba[0])
    return {
        "label": "FAKE NEWS" if pred == 1 else "REAL NEWS",
        "confidence": round(max(fake_prob, real_prob) * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "real_probability": round(real_prob * 100, 2),
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }

@app.route("/")
def home():
    return render_template("index.html", metadata=metadata)

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if len(text.strip()) < 20:
        return jsonify({"error": "Please enter a longer headline/article."}), 400
    try:
        return jsonify(predict_text(text))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.post("/bulk")
def bulk():
    if "file" not in request.files:
        return jsonify({"error": "CSV file is required."}), 400
    try:
        df = pd.read_csv(request.files["file"])
        text_col = next((c for c in ["text","Text","title","Title","content","Content"] if c in df.columns), None)
        if not text_col:
            return jsonify({"error": "CSV must contain text, title, or content column."}), 400
        preds = []
        confs = []
        for text in df[text_col].fillna("").astype(str):
            if len(text.strip()) < 3:
                preds.append("SKIPPED"); confs.append(0)
            else:
                r = predict_text(text); preds.append(r["label"]); confs.append(r["confidence"])
        df["prediction"] = preds
        df["confidence_percent"] = confs
        out = "reports/bulk_predictions.csv"
        df.to_csv(out, index=False)
        return jsonify({"count": len(df), "file": out})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

load_model()

if __name__ == "__main__":
    app.run(debug=True)
