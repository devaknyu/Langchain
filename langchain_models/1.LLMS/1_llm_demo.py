from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

LLM = GoogleGenerativeAI(model = 'gemini-2.5-flash-lite')

result = LLM.invoke("what is the capital of India?")
print(result)
