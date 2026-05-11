from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model ='gemini-2.5-flash-lite', temperature = 1.8, max_output_tokens = 25)

template = PromptTemplate(
    template= 'I have a question which is {question}, now I want you to answer based on the following \n {text}',
    input_variables= ['question,text']
)

parser = StrOutputParser()

URL ='https://www.amazon.com/PEACE-OUT-Blemishes-Overnight-Hydrocolloid/dp/B07JLH43QJ/ref=sr_1_3_sspa?crid=3JODOUCAA7W7T&dib=eyJ2IjoiMSJ9.Ltfk9IMuuEyDhMZIfpShD5M0VGmWcUfFx7C8YuUo3oBTY1rNpyi9zmSR2AO7hj_X3ZeCLglZ44rPgODbmHJ5G56gahxzcQxHP1qOhwUxCsOGFDf-C04cb5SygA_Cdedl9MfzUEtYMaO7UsAlcJkOk5xaQgI-z7-_cf0-_h408cYKrl1m3Tgy9BbprWunN5y0mf3Xc5fv1ZvUROebZP1QpsGvHrn38Qo6sZi7ysX1-q_bBrdFbtxbl9hXKqD8S03Cg4ipXDH3HFAy5jWc2PPAtfsLnjSifo2jFokJY022RLo.Rk1GoB6YYZz5lXvX9121KAMmb60I-8ZqSA-YaeFfd1A&dib_tag=se&keywords=pimple%2Bpatches&qid=1775167864&sprefix=pimpl%2Caps%2C189&sr=8-3-spons&sp_csd=d2lkZ2V0TmFtZT1zcF9hdGY&th=1'
loader = WebBaseLoader(URL)
docs = loader.load()

chain = template | model | parser

print (chain.invoke({'question': 'How much does it cost?', 'text': docs[0].page_content}))


