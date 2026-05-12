from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from typing import List
from langchain_core.messages import SystemMessage,AIMessage,BaseMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

loader = PyPDFLoader("RAG_Notes.pdf")
documents = loader.load()

model = ChatGroq(model="llama-3.3-70b-versatile")

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)

chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

retrieval = vectorstore.as_retriever(search_kwargs={"k":4})

prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content="""You are a helpful AI Assistant.
            Answer strictly from provided context.
            If the answer is not present in the context then just say "I don't know"."""
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            "context :\n {context} \n\n question: \n {input}\n" 
        )
    ]
)

def conversational_rag(user_input:str,chat_history: List[BaseMessage]):
    docs = retrieval.invoke(user_input)
    context = "\n\n".join(
        f"[Page {doc.metadata.get('page','N/A')} ]\n{doc.page_content}" for doc in docs
    )
    message = prompt.invoke({
        "input" : user_input,
        "context" : context,
        "chat_history" : chat_history
    })

    response = model.invoke(message)
    return response,docs

chat_history: List[BaseMessage] = []

print("Conversational RAG")

while True:
    user_input = input("You:")
    if user_input.lower() == 'exit':
        break
    chat_history.append(HumanMessage(content=user_input))

    responses,sources = conversational_rag(user_input,chat_history=chat_history)

    chat_history.append(AIMessage(content=responses.content))
    print("\nAI:",responses.content)