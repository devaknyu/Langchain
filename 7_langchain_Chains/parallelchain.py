from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

model1 =  ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
model2 = ChatGroq(model="llama-3.1-8b-instant", temperature=1.0)

template1 = PromptTemplate(
    template = "Generate notes for the following text:\n {text}",
    input_variables = ["text"]
)

template2 = PromptTemplate(
    template = "Generate quiz question for the following text:\n {text}",
    input_variables = ["text"]
)

template3 = PromptTemplate(
    template = "combine the provided notes and quiz question into one documentation \n notes -> {notes} \n quiz questions -> {quiz}",
    input_variables= ["notes","quiz"] 
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    notes =  template1 | model1 | parser,
    quiz = template2 | model2 | parser
)

combine_chain = template3 | model1 |parser

chain = parallel_chain | combine_chain

text = """ The history of Futbol Club Barcelona begins from the football club's founding in 1899 up until the present day. FC Barcelona, also known simply as Barcelona and familiarly as Barça, is based in Barcelona, Catalonia, Spain. The club was founded in 1899 by a group of Swiss, Catalan, German, and English footballers led by Joan Gamper. The club played amateur football until 1910 in various regional competitions. In 1910, the club participated in their first of many European competitions, and has since amassed fourteen UEFA trophies and a sextuple. In 1928, Barcelona co-founded La Liga, the top-tier in Spanish football, along with a string of other clubs. As of 2024, Barcelona has never been relegated from La Liga, a record they share with Athletic Bilbao and arch-rival Real Madrid.

The history of Barcelona has often been political. Though it was a club created and run by foreigners, Barcelona gradually became a club associated with Catalan values. In Spain's transition to autocracy in 1925, Catalonia became increasingly hostile towards the central government in Madrid. The hostility enhanced Barcelona's image as a focal point for Catalonism, and when Francisco Franco banned the use of the Catalan language, the stadium of Barcelona became one of the few places the people could express their dissatisfaction. The Spanish transition to democracy in 1978 has not dampened the club's image of Catalan pride. In the 2000s and 2010s – a period of sporting success in the club and an increased focus on Catalan players – club officials have been openly faithful to historic club commitment to the defense of the country, democracy, freedom of expression and the right to decide, and have condemns any action that may impede the full exercise of these rights."""

result = chain.invoke({"text": text})
print(result)
chain.get_graph().print_ascii()