from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
st.header('Summary Tool')

user_input =  st.text_input('Enter your topic here')

if st.button('Summarize'):
    result = model.invoke(user_input)
    st.write(result.content)
