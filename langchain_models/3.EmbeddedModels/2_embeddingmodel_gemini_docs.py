from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embed = GoogleGenerativeAIEmbeddings(model ='gemini-embedding-001', dimensions = 25)

document = [
    "India is a country in South Asia.",
    "The capital of India is New Delhi.",
    "India has a rich cultural heritage.",
    
    ]
result = embed.embed_documents(document)
print(str(result))