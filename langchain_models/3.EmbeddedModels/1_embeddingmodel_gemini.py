from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

emmbedding = GoogleGenerativeAIEmbeddings(model ='gemini-embedding-001', dimensions = 25)

result = emmbedding.embed_query("the capital of India is New Delhi")

print(str(result))