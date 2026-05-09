from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.runnables import RunnableLambda,RunnableBranch,RunnableParallel
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv()

model = ChatGroq(model = "llama-3.3-70b-versatile")

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="The sentiment of the feedback must be either positive or negative.")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(template = "Classify the sentiment of the following text into positive or negative {feedback},{format_instruction}",
                         input_variables = ['feedback'],
                         partial_variables={"format_instruction": parser2.get_format_instructions()})

classifer = prompt1 | model | parser2

prompt2 = PromptTemplate(template="Write an approiate response to this positive feedback {feedback}",
                         input_variables = ['feedback'])

prompt3 = PromptTemplate(template="Write an approiate response to this negative feedback {feedback}",
                         input_variables = ['feedback'])

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', prompt2 | model | parser),
    (lambda x: x.sentiment == 'negative', prompt3 | model |parser),
    RunnableLambda(lambda x: "No Valid Sentiment Detected")
)

chain = classifer | branch_chain
response = chain.invoke({"feedback": "I love the new design of your website!"})

print(response)