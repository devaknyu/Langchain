from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

template1 = PromptTemplate(
    template= 'for the given topic generate a one line tweet I can post {topic}',
    input_variables= ['topic']
)

template2 =  PromptTemplate(
    template= 'for the given topic generate a one line linkdin post I can post {topic}',
    input_variables= ['topic']
)

parser = StrOutputParser()

chain = RunnableParallel({
    'tweet': RunnableSequence(template1,model,parser),
    'linkdin': RunnableSequence(template2,model,parser)
})

result = chain.invoke({'topic': 'Messi'})

print(result['tweet'])
print(result['linkdin'])