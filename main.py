"""
Disaster Tweet Classification Project
Data exploration, cleaning, TF-IDF feature engineering,
model training (Logistic Regression + Random Forest),
evaluation, and a Flask web app for deployment.
"""

import os
import re
import string
import pickle

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

from flask import Flask, request, render_template_string


# =========================================================
# CONFIG
# =========================================================
CSV_PATH = "twitter disaster.csv"
MODEL_PATH = "disaster_model.pkl"
RANDOM_STATE = 42


# =========================================================
# PART 1a: DATA EXPLORATION
# =========================================================
def explore_data(df):
    print("\n===== SHAPE =====")
    print(df.shape)

    print("\n===== DTYPES =====")
    print(df.dtypes)

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== CLASS BALANCE =====")
    print(df["target"].value_counts())
    print(df["target"].value_counts(normalize=True).round(3))

    # Bar chart of class distribution
    plt.figure(figsize=(5, 4))
    df["target"].value_counts().sort_index().plot(kind="bar", color=["#4C72B0", "#DD8452"])
    plt.xticks([0, 1], ["Non-disaster (0)", "Disaster (1)"], rotation=0)
    plt.title("Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()
    print("Saved chart: class_distribution.png")

    # Top keywords most associated with disasters
    if "keyword" in df.columns:
        kw = df.groupby("keyword")["target"].agg(["mean", "count"])
        kw = kw[kw["count"] >= 10].sort_values("mean", ascending=False)
        print("\n===== TOP 10 DISASTER-LINKED KEYWORDS =====")
        print(kw.head(10))


# =========================================================
# PART 1b: DATA PREPARATION (TEXT CLEANING)
# =========================================================
def clean_text(text):
    """
    Cleans a single tweet:
    - lowercases everything
    - removes URLs
    - removes HTML entities like &amp;
    - removes @mentions
    - removes punctuation and numbers
    - removes extra whitespace
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)            # remove URLs
    text = re.sub(r"&\w+;", " ", text)                       # remove HTML entities
    text = re.sub(r"@\w+", " ", text)                        # remove @mentions
    text = re.sub(r"#", "", text)                            # keep hashtag word, drop '#'
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = re.sub(r"\d+", " ", text)                         # remove numbers
    text = re.sub(r"\s+", " ", text).strip()                 # collapse whitespace
    return text


def prepare_data(df):
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)

    # Tokenization: splitting cleaned text into individual word lists
    df["tokens"] = df["clean_text"].apply(lambda t: t.split())

    # Ensure target is numeric 0/1 (already numeric in this dataset)
    if df["target"].dtype == object:
        df["target"] = df["target"].map({"disaster": 1, "not_disaster": 0})

    return df


# =========================================================
# PART 2: FEATURE ENGINEERING + MODEL TRAINING
# =========================================================
def train_models(X_train, y_train):
    # TF-IDF: converts text into numeric features based on word importance
    vectorizer = TfidfVectorizer(
        max_features=5000,    # keep the 5000 most informative words/phrases
        ngram_range=(1, 2),   # use single words AND two-word phrases
        stop_words="english"
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)

    results = {}

    # ---- Model 1: Logistic Regression ----
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_grid = GridSearchCV(lr, {"C": [0.1, 1, 10]}, cv=5, scoring="f1")
    lr_grid.fit(X_train_tfidf, y_train)
    results["Logistic Regression"] = lr_grid.best_estimator_
    print("Best params:", lr_grid.best_params_)

    # ---- Model 2: Random Forest ----
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    rf_grid = GridSearchCV(rf, {"n_estimators": [100, 200], "max_depth": [None, 20]}, cv=5, scoring="f1")
    rf_grid.fit(X_train_tfidf, y_train)
    results["Random Forest"] = rf_grid.best_estimator_
    print("Best params:", rf_grid.best_params_)

    return results, vectorizer


# =========================================================
# PART 3: MODEL EVALUATION
# =========================================================
def evaluate_models(results, vectorizer, X_test, y_test):
    X_test_tfidf = vectorizer.transform(X_test)
    scores = {}

    for name, model in results.items():
        preds = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        scores[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

        print(f"\n===== {name} =====")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(classification_report(y_test, preds, target_names=["Non-disaster", "Disaster"]))

        # Confusion matrix
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(4, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Non-disaster", "Disaster"],
                    yticklabels=["Non-disaster", "Disaster"])
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(f"confusion_matrix_{name.replace(' ', '_')}.png")
        plt.close()

        # ROC curve
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test_tfidf)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_auc = auc(fpr, tpr)
            plt.figure(figsize=(4, 4))
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
            plt.title(f"ROC Curve - {name}")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"roc_curve_{name.replace(' ', '_')}.png")
            plt.close()

        print(f"Saved charts for {name}")

    return scores


# =========================================================
# TRAINING PIPELINE (Parts 1-3) - runs only if no saved model exists
# =========================================================
def run_training_pipeline():
    print("Loading data...")
    df = pd.read_csv(CSV_PATH)

    explore_data(df)

    print("\nCleaning text...")
    df = prepare_data(df)

    print("\nSplitting into train/test sets (80/20)...")
    X = df["clean_text"]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    results, vectorizer = train_models(X_train, y_train)
    scores = evaluate_models(results, vectorizer, X_test, y_test)

    # Pick the best model based on F1-score
    best_name = max(scores, key=lambda k: scores[k]["f1"])
    best_model = results[best_name]
    print(f"\n>>> BEST MODEL: {best_name} (F1={scores[best_name]['f1']:.4f}) <<<")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": best_model, "vectorizer": vectorizer}, f)
    print(f"\nSaved trained model to {MODEL_PATH}")


# =========================================================
# PART 4: FLASK WEB APPLICATION
# =========================================================
PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Disaster Tweet Classifier</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 600px; margin: 60px auto; padding: 20px; }
        textarea { width: 100%; height: 100px; font-size: 16px; padding: 10px; }
        button { padding: 10px 20px; font-size: 16px; margin-top: 10px; cursor: pointer; }
        .result { margin-top: 20px; padding: 15px; border-radius: 8px; font-size: 18px; }
        .disaster { background: #fde2e2; color: #a30000; }
        .safe { background: #e2fde5; color: #036b0e; }
    </style>
</head>
<body>
    <h2>Disaster Tweet Classifier</h2>
    <p>Paste a tweet below to check if it describes a real disaster.</p>
    <form method="POST">
        <textarea name="tweet" placeholder="e.g. Forest fire near La Ronge Sask. Canada">{{ tweet or "" }}</textarea><br>
        <button type="submit">Classify</button>
    </form>

    {% if result %}
    <div class="result {{ 'disaster' if prediction == 1 else 'safe' }}">
        <strong>{{ result }}</strong><br>
        Confidence: {{ confidence }}%
    </div>
    {% endif %}
</body>
</html>
"""


def run_web_app():
    app = Flask(__name__)

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
        model = saved["model"]
        vectorizer = saved["vectorizer"]

    @app.route("/", methods=["GET", "POST"])
    def index():
        tweet = None
        result = None
        prediction = None
        confidence = None

        if request.method == "POST":
            tweet = request.form.get("tweet", "")
            cleaned = clean_text(tweet)
            vec = vectorizer.transform([cleaned])
            prediction = int(model.predict(vec)[0])

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                confidence = round(max(proba) * 100, 1)
            else:
                confidence = "N/A"

            result = "Real Disaster Tweet" if prediction == 1 else "Not a Disaster Tweet"

        return render_template_string(
            PAGE, tweet=tweet, result=result, prediction=prediction, confidence=confidence
        )

    print("\nStarting web app... open http://127.0.0.1:5000 in your browser")
    app.run(debug=True, use_reloader=False)


# =========================================================
# MAIN ENTRY POINT
# =========================================================
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("No saved model found - running full training pipeline first.\n")
        run_training_pipeline()
    else:
        print(f"Found existing {MODEL_PATH} - skipping training, launching web app directly.")
        print("(Delete this file if you want to retrain the model.)\n")

    run_web_app()
