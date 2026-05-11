from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from langchain_core.prompts import PromptTemplate


load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
template1 = PromptTemplate(
    template= 'tell me a joke about {topic}',
    input_variables= ['topic']
)
template2 = PromptTemplate(
    template= 'Explain me this joke, {joke}',
    input_variables= ['joke']
)

parser = StrOutputParser()

chain = RunnableSequence(template1,model,parser,template2,model,parser)
print (chain.invoke({'topic': 'dogs'}))
