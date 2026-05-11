from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from dotenv import load_dotenv
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate 

load_dotenv()

video_id = "lwq24uAlKHE"
try:
    yt_api = YouTubeTranscriptApi()
    transcript_list = yt_api.fetch(video_id, languages=["en"])
    transcript = " ".join(snippet.text for snippet in transcript_list)
except TranscriptsDisabled:
    print("No caption avaliable for this video")


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)

chunk = splitter.create_documents([transcript])

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = FAISS.from_documents(chunk, embedding_model)

retriver = vector_store.as_retriever(search_typr='similarity', searcg_kwargs= {'k': 4})
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)


def format_docs(retrived_docs):
    context = "\n\n".join(doc.page_content for doc in retrived_docs)
    return context

parallel_chain = RunnableParallel({
    'context': retriver | RunnableLambda(format_docs),
    'question': RunnablePassthrough() 
})

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context of a YouTube video.
      the user MIGHT refer the transcript as video
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser
res = main_chain.invoke('Summarize the video')

print(res)