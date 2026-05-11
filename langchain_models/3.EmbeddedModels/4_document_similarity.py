from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embed = GoogleGenerativeAIEmbeddings(model= 'gemini-embedding-001', dimensions=200)

documents = [
    "Ronaldo is the best goal scorer in football history.",
    "Neymar is  the best dribbler in football history.",
    "Messi is the best player in football history.",
    "Maldini is the best defender in football history.",
    "sunil chetri is the best Indian footballer in history.",
]

querry = "tell me about neymar"

document_embed = embed.embed_documents(documents)
querry_embed = embed.embed_query(querry)

score = cosine_similarity([querry_embed], document_embed)[0]
index, score = sorted(list(enumerate(score)), key = lambda x: x[1])[-1]

print(querry)
print(documents[index])
print(f"Similarity Score:{score}")