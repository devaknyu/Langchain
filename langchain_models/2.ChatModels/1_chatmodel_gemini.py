from  langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model ='gemini-2.5-flash-lite', temperature = 1.8, max_output_tokens = 25) #temperature controls randomness (higher = more random, lower = more deterministic) 
result = model.invoke("give me a poem about Football")

print(result.content)