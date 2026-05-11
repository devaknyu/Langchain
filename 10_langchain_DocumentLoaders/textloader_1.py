from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")
template = PromptTemplate(
    template='summarize this poem. \n {poem}',
    input_variables= ['poem']
)
parser = StrOutputParser()

chain = template | model | parser

loader= TextLoader('poem.txt', encoding ='utf-8')
docs = loader.load()

print(chain.invoke({'poem': docs[0].page_content}))