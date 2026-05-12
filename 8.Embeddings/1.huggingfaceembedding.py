from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

text = "Langchain is a framework for building applications with LLMs. It provides tools and abstractions to make it easier to work with language models and create powerful applications."

result = embeddings.embed_query(text)
print(result)

