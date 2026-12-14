import os
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

print("=== GROQ ===")
for m in sorted(Groq(api_key=os.getenv("GROQ_API_KEY")).models.list().data, key=lambda m: m.id):
    print(m.id)

print("\n=== GEMINI ===")
for m in genai.Client(api_key=os.getenv("GOOGLE_API_KEY")).models.list():
    if "generateContent" in (m.supported_actions or []):
        print(m.name.removeprefix("models/"))
        