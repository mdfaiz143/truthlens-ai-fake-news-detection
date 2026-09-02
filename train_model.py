import os, re, json, urllib.request
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

FAKE_URL = "https://raw.githubusercontent.com/sabin74/fake_news_detection/main/Fake.csv"
TRUE_URL = "https://raw.githubusercontent.com/sabin74/fake_news_detection/main/True.csv"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

def clean_text(text):
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def download_data():
    for name, url in [("Fake.csv", FAKE_URL), ("True.csv", TRUE_URL)]:
        path = os.path.join("data", name)
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)

def load_data():
    download_data()
    fake = pd.read_csv("data/Fake.csv"); fake["label"] = 1
    true = pd.read_csv("data/True.csv"); true["label"] = 0
    df = pd.concat([fake, true], ignore_index=True)
    title = df["title"].fillna("") if "title" in df else ""
    body = df["text"].fillna("") if "text" in df else ""
    df["content"] = (title.astype(str) + " " + body.astype(str)).map(clean_text)
    df = df[df["content"].str.len() >= 20].drop_duplicates("content")
    return df[["content", "label"]]

df = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1,2),
        min_df=2, max_df=0.95, sublinear_tf=True, max_features=180000
    )),
    ("clf", LogisticRegression(max_iter=1200, C=2.0, class_weight="balanced"))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {
    "model": "TF-IDF + Logistic Regression",
    "dataset_size": int(len(df)),
    "test_size": int(len(X_test)),
    "accuracy": round(accuracy_score(y_test, pred) * 100, 2),
    "precision": round(precision_score(y_test, pred, zero_division=0) * 100, 2),
    "recall": round(recall_score(y_test, pred, zero_division=0) * 100, 2),
    "f1": round(f1_score(y_test, pred, zero_division=0) * 100, 2)
}

joblib.dump(model, "models/fake_news_pipeline.pkl")
with open("models/metadata.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

cm = confusion_matrix(y_test, pred)
pd.DataFrame(cm, index=["Actual Real","Actual Fake"],
             columns=["Pred Real","Pred Fake"]).to_csv("reports/confusion_matrix.csv")

print("\nMODEL PERFORMANCE")
for k in ["accuracy","precision","recall","f1"]:
    print(f"{k.title():10}: {metrics[k]}%")
print("\nClassification report:")
print(classification_report(y_test, pred, target_names=["Real","Fake"], zero_division=0))
print("\nModel saved. Now run: python app.py")
