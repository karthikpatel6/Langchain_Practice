from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document 
from langchain_huggingface import HuggingFaceEmbeddings

documents = [
    Document(page_content="LMMs are trained on a large corpus of text data and can generate human-like text based on the input they receive."),
    Document(page_content="Large Language Models are particularly trained using transformers architecture"),
    Document(page_content="Chroma is a lightweight vector database used in langchain"),
    Document(page_content="embeddings convert text into numerical representation"),
    Document(page_content="OpenAI proves powerful embeddings models that can be used in langchain")
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2,"lambda_mult" : 0.25}
    )

query = "What is a Large Language Model?"

result = retriever.invoke(query)
print(result)