from langchain_huggingface import HuggingFaceEmbeddings

embed = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
text = "The capital of India is New Delhi."
vector = embed.embed_query(text)
print(str(vector))