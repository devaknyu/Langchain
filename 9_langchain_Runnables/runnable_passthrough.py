from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

template1 = PromptTemplate(
    template= ' Tell me a joke about {topic}',
    input_variables= ['topic'] 
)


template2 = PromptTemplate(
    template= ' explain me this joke: {joke}',
    input_variables= ['joke'] 
)

parser = StrOutputParser()

joke_gen = RunnableSequence(template1,model,parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explaination': RunnableSequence(template2,model,parser)
    
})

final_chain = RunnableSequence(joke_gen,parallel_chain)

print(final_chain.invoke({'topic': 'AI'}))