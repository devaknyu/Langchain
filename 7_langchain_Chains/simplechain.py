from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

parser = StrOutputParser()

template = PromptTemplate(
    template =" Tell 3 interesting facts about  {topic}",
    input_variables=["topic"]
)

chain = template | model | parser
result = chain.invoke({"topic":"Messi"})

print(result)
chain.get_graph().print_ascii()