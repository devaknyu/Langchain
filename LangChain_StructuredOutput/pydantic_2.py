from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Optional, Annotated,List, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

class Review(BaseModel):
    key_insights:str = Field(description="The main points or insights from the review.")
    summary:str = Field(description="A brief summary of the review.")
    sentiment:Literal["pos","neg"] = Field(description="The overall sentiment of the review, either 'pos' for positive or 'neg' for negative.")
    pros: Optional[List[str]] = Field(default=None, description="A list of pros mentioned in the review, if any.")
    cons: Optional[List[str]] = Field(default=None, description="A list of cons mentioned in the review, if any.")
    NAME: Optional[str] = Field(default=None, description="The name of the reviewer.")


structured_model = model.with_structured_output(Review)

result = structured_model.invoke("The movie was fantastic! I loved the plot and the acting was superb. ~Devak")
result_json = result.model_dump_json()
result_dict = dict(result)
print(result_dict['NAME'])
