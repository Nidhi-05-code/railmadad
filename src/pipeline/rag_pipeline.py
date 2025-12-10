import os
from src.services.classifier_service import ComplaintClassifier
from src.services.retriever import ComplaintRetriever

from src.services.llm_client import LLMService

class RAGPipeline:
    def __init__(self):
        print("Initializing RAG Pipeline...")

        self.classifier = ComplaintClassifier()
        self.retriever = ComplaintRetriever()
        self.llm = LLMService()

    def process(self, user_query):
        print("\n--- Processing User Query ---")

        # 1. Classify category
        category = self.classifier.predict(user_query)
        print(f"Predicted category: {category}")

        # 2. Retrieve similar complaints
        similar_cases = self.retriever.retrieve_similar(user_query)
        print(f"Retrieved top {len(similar_cases)} similar cases.")

        # 3. Generate response using LLM
        print("\nDEBUG similar_cases:", similar_cases)
        response = self.llm.generate_response(user_query, category, similar_cases)

        return {
            "category": category,
            "similar_cases": similar_cases,
            "response": response
        }


if __name__ == "__main__":
    rag = RAGPipeline()
    query = input("Enter your complaint: ")
    result = rag.process(query)
    print("\nAssistant Response:\n", result["response"])
