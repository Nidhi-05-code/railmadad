import joblib
import os

class ComplaintClassifier:
    def __init__(self):
        base_path = os.path.dirname(os.path.abspath(__file__))

        # Correct paths
        model_path = os.path.join(base_path, "..", "..", "models", "classifier.pkl")
        vectorizer_path = os.path.join(base_path, "..", "..", "models", "vectorizer.pkl")

        print("Loading classifier model from:", model_path)
        print("Loading vectorizer from:", vectorizer_path)

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]

