from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()
model = ChatGroq(model="llama-3.3-70b-versatile")

class Schema(TypedDict):
    key_themes: Annotated[list[str], "must write down all the key themes discussed in the review in the list"]
    summary: Annotated[str, "must write down a brief summary of the review"]
    sentiment: Annotated[str, "must return the sentiment of the review, either Positive or Negative"]
    pros: Annotated[Optional[list[str]],"Write down all the pros inside the list"]
    cons: Annotated[Optional[list[str]],"Write down all the cons inside the list"]


structured_model = model.with_structured_output(Schema)

prompts = """
    Google Pixel 6 is a great phone with an amazing camera and a sleek design. The battery life is decent, but it could be better. The software is smooth and user-friendly, but it lacks some customization options. Overall, I am satisfied with the performance, but I wish there were more optimization for gaming.
    Can you provide a summary of this review, determine the sentiment (positive, negative, or neutral), and list the key themes, pros, and cons mentioned in the review?
"""
response = structured_model.invoke(prompts)
print(response)