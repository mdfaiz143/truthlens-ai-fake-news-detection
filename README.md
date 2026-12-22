# TruthLens AI 🔍

## Explainable Fake News Detection Using NLP and Machine Learning

TruthLens AI is a machine-learning based web application that analyzes news headlines or article text and predicts whether the input resembles **Real News** or **Fake News** based on patterns learned from a labeled news dataset.

> **Important:** TruthLens AI is a statistical classification system. It does not independently verify facts or guarantee that a news story is true.

---

## 🎯 Project Objective

The main objective of this project is to demonstrate how Natural Language Processing (NLP) and Machine Learning can be used to identify linguistic patterns associated with fake and real news.

The system provides an easy-to-use web interface where users can:

- Enter a news headline or article
- Get a Real/Fake prediction
- View prediction confidence
- View model performance metrics
- Scan multiple news records using CSV upload

---

## 🧠 Machine Learning Approach

The project follows this pipeline:

**News Text → Text Cleaning → TF-IDF Feature Extraction → Logistic Regression → Prediction**

### Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- HTML
- CSS
- JavaScript

---

## 📊 Model Performance

The trained model achieved the following performance on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 99.00% |
| Precision | 99.46% |
| Recall | 98.35% |
| F1 Score | 98.90% |

These results represent performance on the selected test dataset and should not be interpreted as guaranteed real-world fact verification.

---

## 🌐 Application Features

### 1. News Analyzer
Users can paste a headline or article and receive a prediction.

### 2. Confidence Score
The application displays the model's estimated probability for the predicted class.

### 3. Model Metrics Dashboard
The interface displays Accuracy, Precision, Recall and F1 Score.

### 4. Bulk CSV Scanner
Multiple news records can be analyzed using a CSV file containing a suitable text, title or content column.

---

## 📁 Project Structure

```text
TruthLens_AI_Fake_News_Detection_Project/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── sample_news.csv
│
├── models/
│   ├── fake_news_pipeline.pkl
│   └── metadata.json
│
├── reports/
│
├── static/
│   └── style.css
│
└── templates/
    └── index.html
```

---

## ⚙️ How to Run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate.bat
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Then open http://127.0.0.1:5000 in your browser.
