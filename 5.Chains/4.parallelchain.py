from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()

model1 = ChatGroq(model = "llama-3.3-70b-versatile")

model2 = ChatGroq(model = "llama-3.3-70b-versatile")

prompt1 = PromptTemplate(template="Generate a short and simple notes from the following text {text}",
                         input_variables=['text'])

prompt2 = PromptTemplate(template="Generate 5 short question and answer from the following text {text}",
                         input_variables=['text'])

prompt3 = PromptTemplate(template="Merge the provided notes and question answers into a single documnet {notes},{qa}",
                         input_variables=['notes','qa'])

parser = StrOutputParser()

runnable_chain = RunnableParallel(
    {
        "notes" : prompt1 | model1 | parser,
        "qa" : prompt2 | model2 |parser
    }
)
merge_chain = prompt3 | model1 | parser

final_chain = runnable_chain | merge_chain

text = """Retrieval-Augmented Generation (RAG) is a powerful technique used in modern AI systems.
It combines document retrieval with natural language generation to improve response quality.
A RAG system first searches for relevant information from a knowledge source.
The retrieved content is then provided to the language model as additional context.
This process helps the model generate more accurate and reliable answers.
RAG reduces the chances of hallucination in AI-generated responses.
It is commonly used in intelligent chatbots and virtual assistants.
Many companies use RAG to build domain-specific AI applications.
Vector databases play an important role in storing document embeddings.
Embeddings convert text into numerical representations for similarity comparison.
Semantic search techniques help retrieve the most relevant documents efficiently.
RAG systems are widely used in healthcare, finance, and education industries.
Frameworks like LangChain
 simplify the development of RAG pipelines.
LlamaIndex
 is another popular framework for connecting data sources with language models.
RAG is becoming an essential approach for building trustworthy and knowledge-aware AI systems."""

result = final_chain.invoke(text)
print(result)