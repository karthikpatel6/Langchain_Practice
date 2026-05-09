from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

model = ChatGroq(model = "llama-3.3-70b-versatile")

template = PromptTemplate(template="generate 3 facts about topic {topic}",
                          input_variables=['topic'])
parser = StrOutputParser()
 
chain = template | model | parser ## This a simple chain where the output of one component is directly passed as input to the next component.
response = chain.invoke({"topic": "milky way galaxy"})
print(response)