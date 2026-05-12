from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent

model = ChatGroq(model="llama-3.3-70b-versatile")

@tool
def multiply(a:int,b:int) -> int:
    """Multiply Two Numbers"""
    return a*b

@tool 
def add(a:int,b:int) -> int:
    """Add two numbers"""
    return a+b

tools = [add,multiply]

system_prompts = """You are a helpfull AI Agent. Use tools when necessary. If no tool is required, answer directly"""

agent=create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompts
)

print("LangChain Basic Agent. type exit to quit")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = agent.invoke(
        {"messages" : [{'role' : 'user','content' : user_input}]}
    )
    print("\nAI: ",response['messages'][-1].content)

