import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("\nFetching available models...\n")

models = genai.list_models()
for m in models:
    print(m.name)
