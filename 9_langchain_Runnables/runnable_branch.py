from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.runnables import  RunnableSequence, RunnableParallel, RunnableBranch, RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

template1 = PromptTemplate(
    template= 'Generate a detailed report on {topic}',
    input_variables= ['topic']
)

template2 = PromptTemplate(
    template= 'Generate a summary on the following report, \n {text}',
    input_variables= ['text']
)

parser = StrOutputParser()

report_gen_chain = template1 | model | parser

conditional_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, template2 | model | parser),
    RunnablePassthrough()
)

final_chain = report_gen_chain | conditional_chain

print(final_chain.invoke({'topic': 'Ronaldo'}))