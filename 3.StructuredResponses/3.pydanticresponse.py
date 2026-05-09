from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()
model = ChatGroq(model="llama-3.3-70b-versatile")

class Schema(BaseModel):
    key_themes: list[str]=Field(description="Write down the key themes discussed in the review in a list")
    summary: str=Field(description="A brief summary of the review")
    sentiment: Literal["pos","neg"]=Field(description="Return sentiment of the review")
    pros: Optional[list[str]]=Field(default=None, description="Write down all the pros in the list")
    cons: Optional[list[str]]=Field(default=None, description="Write down all the cons in the list")
    name: Optional[str]=Field(default=None, description="Write down the name of the product if mentioned in the review")

structured_model = model.with_structured_output(Schema)
prompts = """
    Google Pixel 6 is a great phone with an amazing camera and a sleek design. The battery life is decent, but it could be better. The software is smooth and user-friendly, but it lacks some customization options. Overall, I am satisfied with the performance, but I wish there were more optimization for gaming.
    Can you provide a summary of this review, determine the sentiment (positive or negative), and list the key themes, pros, cons, and name of the product mentioned in the review?
"""
response = structured_model.invoke(prompts)
print(response)
