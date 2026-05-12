import streamlit as st # streamlit is used for frontend
import sqlite3 # the database
import uuid # unique identitier
from typing import List
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder


# database
conn = sqlite3.connect("chat_memory.db",check_same_thread=False)
curser = conn.cursor()

curser.execute(
    """
    CREATE TABLE IF NOT EXISTS chat_history (
    session_id TEXT,
    role TEXT,
    content TEXT
    )
    """
)

conn.commit()

def save_message(session_id:str,role:str,content:str):
    curser.execute(
        "INSERT INTO chat_history VALUES (?,?,?)",
        (session_id,role,content)
    )
    conn.commit()

def load_chat_history(session_id:str)-> List[BaseMessage]:
    curser.execute(
        "Select role, content from chat_history where session_id=?",(session_id,),
    )
    rows = curser.fetchall()
    history: List[BaseMessage] = []

    for role,content in rows:
        if role == "human":
            history.append(HumanMessage(content=content))
        elif role == "ai":
            history.append(AIMessage(content=content))
    return history

def get_all_session():
    curser.execute(
        "SELECT DISTINCT session_id FROM chat_history ORDER BY rowid DESC"
    )            
    return [row[0] for row in curser.fetchall()]

## Streamlit

st.set_page_config(page_title="Conversational RAG",layout="wide")
st.title("Conversational RAG with memory")

st.sidebar.title("Chats")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat_history = []

if st.sidebar.button("New Chat"):
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat_history = []

st.sidebar.markdown("Previous Conversations")

for sid in get_all_session():
    if st.sidebar.button(sid[:8]):
        st.session_state.session_id = sid
        st.session_state.chat_history = load_chat_history(sid)

session_id = st.session_state.session_id

@st.cache_resource 
def load_vectorstore():
    loader = PyPDFLoader("RAG_Notes.pdf")
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(document)
    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    return vectorstore

vector_store = load_vectorstore()
retriever = vector_store.as_retriever(search_kwargs={"k" : 4})

model = ChatGroq(model="llama-3.3-70b-versatile")

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
                You are a helpful AI assistant. Answer strictly from provided context
                If the answer is not present, just say i don't Know.
            """           
        ),
        MessagesPlaceholder(variable_name="chat_history"),(
            "human",
            "context: {context}\n,question {input}"
        )
    ]
)

def conversation_rag(user_input:str, chat_history: List[BaseMessage]):
    docs = retriever.invoke(user_input)
    context = "\n\n".join(
        f"[Page {d.metadata.get('page','N/A')}]\n {d.page_content}" for d in docs
    )
    messages = prompt.invoke(
        {
            "input" : user_input,
            "context" : context,
            "chat_history" : chat_history
        }
    )
    response = model.invoke(messages)
    return response,docs

if not st.session_state.chat_history:
    st.session_state.chat_history = load_chat_history(session_id)

for msg in st.session_state.chat_history:
    if isinstance(msg,HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg,AIMessage):
        st.chat_message("user").write(msg.content)
user_input = st.chat_input("Ask a question from the pdf")

if user_input:
    st.chat_message("user").write(user_input)
    save_message(session_id,"human",user_input)
    st.session_state.chat_history.append(HumanMessage(content=user_input))

    response,source = conversation_rag(
        user_input,st.session_state.chat_history
    )

    st.chat_message("AI").write(response.content)
    save_message(session_id,"ai",response.content)
    st.session_state.chat_history.append(AIMessage(content=response.content))
