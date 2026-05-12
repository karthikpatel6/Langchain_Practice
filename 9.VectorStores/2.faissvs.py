from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

texts = [
    "LMMs are trained on a large corpus of text data and can generate human-like text based on the input they receive.",
    "Large Language Models are particularly trained using transformers architecture",
    "Chroma is a lightweight vector database used in langchain",
    "embeddings convert text into numerical representation"
    ]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_texts(
    texts=texts,
    embedding=embeddings
)

query = "What is Chroma?"
result = vectorstore.similarity_search(query,k=1)
print(result)