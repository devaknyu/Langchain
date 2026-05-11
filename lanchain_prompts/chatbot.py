from langchain_google_genai import  ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=1.0)
Chat_history  = [SystemMessage(content="You are a helpful assistant.")]
while True:
    user_input = input("YOU: ")
    Chat_history.append(HumanMessage(content=user_input))
    if user_input == "exit":
        exit = "Exiting the chatbot. Goodbye!"
        Chat_history.append(SystemMessage(content=exit))
        print(exit)
        break
    response = model.invoke(Chat_history)
    Chat_history.append(AIMessage(content=response.content))
    print("BOT:", response.content)
print(Chat_history)