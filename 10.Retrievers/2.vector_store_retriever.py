from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()

document = [
    Document(page_content="LMMs are trained on a large corpus of text data and can generate human-like text based on the input they receive."),
    Document(page_content="Large Language Models are particularly trained using transformers architecture"),
    Document(page_content="Chroma is a lightweight vector database used in langchain"),
    Document(page_content="embeddings convert text into numerical representation"),
    Document(page_content="OpenAI proves powerful embeddings models that can be used in langchain")
]

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    documents=document,
    embedding=embeddings,
    collection_name="my_collections"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

query = "What is Chroma?"

results = retriever.invoke(query)

print(results)


