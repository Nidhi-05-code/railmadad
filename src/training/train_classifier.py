import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
import os

# Load dataset
df = pd.read_csv("../data/complaints.csv")

X = df["text"]
y = df["category"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create SVM pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("svm", LinearSVC())
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
preds = pipeline.predict(X_test)
print(classification_report(y_test, preds))

# Save model
os.makedirs("../models", exist_ok=True)
joblib.dump(pipeline, "../models/tfidf_svm_pipeline.joblib")

print("Model saved!")
