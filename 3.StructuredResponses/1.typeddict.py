from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()
model = ChatGroq(model="llama-3.3-70b-versatile")

#Schema
class Review(TypedDict):
    summary: str
    sentiment: str

#Prompt
prompt = """
    The hardware is great,but the software feels bloated.
    There are many preinstalled apps that I never use, and they take up a lot of storage space.
    The battery life is decent, but it could be better. Overall, I am satisfied with the performance, but I wish there were more optimization for gaming.
    Can you provide a summary of this review and determine the sentiment (positive, negative, or neutral)?
"""

structured_response = model.with_structured_output(Review)
response = structured_response.invoke(prompt)
print(response)
