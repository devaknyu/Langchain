from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Optional, Annotated,List, Literal
from pydantic import BaseModel, Field
import json
load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
    
json_loaded = json.load(open('C:\\Users\\devak\\OneDrive\\Desktop\\Langchain\\LangChain_StructuredOutput\\json_schema.json'))


structured_model = model.with_structured_output(json_loaded)

result = structured_model.invoke("The movie was fantastic! I loved the plot and the acting was superb. ~Devak")

print(result)
