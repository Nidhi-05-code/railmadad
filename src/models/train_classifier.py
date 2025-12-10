import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import os

DATA_PATH = "C:/Users/Hp/OneDrive/Desktop/railmadad/data/processed/complaints_clean.csv"
MODEL_DIR = "C:/Users/Hp/OneDrive/Desktop/railmadad/models"

def train_classifier():
    print("Loading cleaned dataset...")
    df = pd.read_csv(DATA_PATH)

    X = df["text"]
    y = df["category"]

    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    print("Evaluating model...")
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    print("Saving model + vectorizer...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, f"{MODEL_DIR}/classifier.pkl")
    joblib.dump(vectorizer, f"{MODEL_DIR}/vectorizer.pkl")

    print("\nDONE! Model saved in /models")

if __name__ == "__main__":
    train_classifier()
