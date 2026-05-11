from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0) 

template1 = PromptTemplate(
    template="write a detailed report on {topic}",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template="write a 3 point summary on {text}",
    input_variables=["text"]
)

#without StrOutputParser

# prompt1 = template1.invoke({"topic": "AI Ethics"})
# result =model.invoke(prompt1)
# prompt2 = template2.invoke({"text": result.content})
# result1 = model.invoke(prompt2)
# print(result1.content)

#with StrOutputParser

parser = StrOutputParser()
chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({"topic": "AI Ethics"})
print(result)

