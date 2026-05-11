from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model =  ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

class feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description = "Classify the feedback sentiment in to positive or negative") 
parser1 = StrOutputParser()
parser2 = PydanticOutputParser(pydantic_object= feedback)

template1 = PromptTemplate(
    template= "Given is the customer feedback for a given product, classify if the feedback is negative or positive. feedback -> {feedback} \n {format_instructions} ",
    input_variables = ["feedback"],
    partial_variables =  {"format_instructions": parser2.get_format_instructions()}
)
template2 = PromptTemplate(
    template ="Write an 1  line appropriate response to this positive feedback.\n {feedback} ",
    input_variables= ["feedback"]
)

template3 = PromptTemplate(
    template ="Write an 1 line appropriate response to this negative feedback.\n {feedback} ",
    input_variables= ["feedback"]
)
feedback_chain = template1 | model | parser2

# print(feedback_chain.invoke({"feedback" : "This is an great phone"}))

conditional_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", template2 | model | parser1 ),
    (lambda x: x.sentiment == "negative", template3 | model | parser1),
    RunnableLambda(lambda x: "Can't find sentiment.")
)

chain = feedback_chain | conditional_chain
result = chain.invoke({"feedback" : "This is an amazing phone"})
print(result)

chain.get_graph().print_ascii()