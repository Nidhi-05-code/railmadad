class DialogManager:
    def __init__(self, classifier, retriever, llm):
        self.classifier = classifier
        self.retriever = retriever
        self.llm = llm

    def handle_user_query(self, user_query: str):
        # Step 1: Classify
        category = self.classifier.predict(user_query)

        # Step 2: Retrieve similar complaints
        similar_cases = self.retriever.search(user_query)

        # Step 3: Generate final LLM response
        final_answer = self.llm.generate_response(
            user_query=user_query,
            category=category,
            similar_cases=similar_cases
        )

        return {
            "category": category,
            "similar_cases": similar_cases,
            "response": final_answer
        }
