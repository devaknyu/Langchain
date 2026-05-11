from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq 
from dotenv import load_dotenv

load_dotenv()

def counts(text):
    return len(text.split()) 

model = ChatGroq(model="llama-3.1-8b-instant")

template1 = PromptTemplate(
    template = 'Tell me a joke about {topic}',
    input_variables= ['topic']
)

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(template1,model,parser) 

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'count': RunnableLambda(counts)

})

final_chain = joke_gen_chain | parallel_chain

result = final_chain.invoke({'topic': 'Italy'})
print("""{}\n word count:{}""".format(result['joke'],result['count']))