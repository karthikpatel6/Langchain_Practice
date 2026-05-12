from dotenv import load_dotenv
load_dotenv()
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage,SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os

DOC_FOLDER = "docs"
all_documents : List[Document] = []

for file in os.listdir(DOC_FOLDER):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DOC_FOLDER,file))
        docs = loader.load()

        for d in docs:
            d.metadata['source_document'] = file

        all_documents.extend(docs)

print(f"Loaded {len(all_documents)} pages from multiple documents")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(all_documents)
print(f"Total chunks created {len(chunks)}")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="multi_doc_rag"
)

retriever = vectorstore.as_retriever(search_kwargs={"k" : 4})
model = ChatGroq(model="llama-3.3-70b-versatile")

prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content=("""
                You are an expect assistant
                Answer only using the provided context.
                If multiple documents are involved,clearly mention them.
                If the answer is not present, just say i don't know
            """)
        ),
        (
            "human",
            "Context: {context}, question: {question}"
        )
    ]
)


def multi_document_rag(query:str):
    docs = retriever.invoke(query)
    context = "\n\n".join(f"""[Document: {d.metadata.get("source_document")}]
    {d.page_content}""" for d in docs)

    messages = prompt.invoke(
        {
            "context" : context,
            "question" : query
        }
    )
    response = model.invoke(messages)
    return response.content, docs

print(f"Multi Document RAG,type exit to quit")

while True:
    query = input()
    if query.lower() == "exit":
        break
    answer,source = multi_document_rag(query)
    print("AI Answer: ",answer)

    for i,d in enumerate(source):
        print(f"""{i+1}. {d.metadata.get('source_document')}""")
