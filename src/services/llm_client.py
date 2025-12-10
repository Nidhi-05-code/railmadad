import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

class LLMService:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")

        self.client = genai.Client(api_key=api_key)
        self.model = "models/gemini-2.5-flash"   # ← NEW model

    def generate_response(self, user_query, category, similar_cases):
        if not similar_cases:
            similar_text = "No similar past complaints were found."
        else:
            trimmed_cases = similar_cases[:5]
            similar_text = "\n".join([case.get("text", "") for case in trimmed_cases])

        prompt = f"""
You are an AI assistant for Railway Customer Support (RailMadad).

Complaint:
{user_query}

Detected Category:
{category}

Relevant Past Cases:
{similar_text}

TASK:
Generate a helpful, empathetic, and structured response for the passenger.
"""

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )
            return response.text.strip()

        except Exception as e:
            return f"LLM Error: {str(e)}"
