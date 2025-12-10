import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ComplaintRetriever:
    def __init__(self):
        dataset_path = os.path.join(
            os.path.dirname(__file__),
            "..", "..", "data", "processed", "complaints_clean.csv"
        )

        dataset_path = os.path.abspath(dataset_path)
        print(f"Loading complaints dataset from: {dataset_path}")

        self.data = pd.read_csv(dataset_path)

        # Create embeddings
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.embeddings = self.vectorizer.fit_transform(self.data["text"])

    def retrieve_similar(self, query, top_k=5):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.embeddings).flatten()

        top_indices = scores.argsort()[-top_k:][::-1]

        results = []
        for i in top_indices:
            results.append({
                "text": self.data.iloc[i]["text"],
                "category": self.data.iloc[i]["category"],
                "score": float(scores[i])
            })

        # Handle no similar cases
        if len(results) == 0 or all(r["score"] == 0 for r in results):
            return [{
                "text": "No closely matching past complaints found.",
                "category": None,
                "score": 0.0
            }]

        return results
