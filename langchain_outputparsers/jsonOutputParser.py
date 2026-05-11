from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
parser = JsonOutputParser()

template = PromptTemplate(
    template="give me the name,age and city of a fiction person\n{json_constraints}",
    input_variables=[],
    partial_variables={"json_constraints": parser.get_format_instructions()}
)

# prompt = template.format()
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result)


#using chain

chain = template | model | parser
result = chain.invoke({})
print(result)