from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Optional, Annotated,List, Literal

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)

class Review(TypedDict):
    key_insights: Annotated[str, "The main points or insights from the review."]
    summary: Annotated[str, "A brief summary of the review."]
    sentiment: Annotated[Literal["pos","neg"], "The overall sentiment of the review, either 'pos' for positive or 'neg' for negative."]
    pros: Annotated[Optional[List[str]], "A list of pros mentioned in the review, if any."]
    cons: Annotated[Optional[List[str]], "A list of cons mentioned in the review, if any."]
    NAME: Annotated[Optional[str], "The name of the reviewer."]


structured_model = model.with_structured_output(Review)

result = structured_model.invoke("The movie was fantastic! I loved the plot and the acting was superb. ~Devak")

print(result)
