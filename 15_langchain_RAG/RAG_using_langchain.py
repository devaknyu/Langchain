from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from dotenv import load_dotenv
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import  FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()
#INDEXING

video_id = "lwq24uAlKHE"
try:
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=["en"])
    transcript = " ".join(snippet.text for snippet in fetched)

except TranscriptsDisabled:
    print("No caption avaliable for this video")


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)

chunks = splitter.create_documents([transcript])

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = FAISS.from_documents(
    chunks,
    embedding_model
)

#RETRIEVER
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 4})

#AUGMENTATION
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

question = " How does one stay motivated?"
retrieved_docs = retriever.invoke(question)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

final_prompt = prompt.invoke({"context": context_text, "question": question})


#GENERATION

answer = llm.invoke(final_prompt)
print(answer.content)