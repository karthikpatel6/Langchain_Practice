from dotenv import load_dotenv
load_dotenv()

# Load PDF Document
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("RAG_Notes.pdf")
documents = loader.load()

# Split the document into smaller chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

docs = text_splitter.split_documents(documents)

# Create embeddings
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vectorstore (chromadb)
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding = embeddings,
    collection_name="rag_collection"
)

# retriever

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "lambda_mult": 0.25}
)

# Initialize the LLM
from langchain_groq import ChatGroq
model = ChatGroq(model="llama-3.3-70b-versatile")

# Create a Prompt Template
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate(
    template="""You are an AI assistant. Use the following context to answer the question.
    If the answer is not present in the context then say i don't Know
    context:{context}
    question : {question}
    """,
    input_variables=['context','question']
)

# OutputParsers

from langchain_core.output_parsers import StrOutputParser
parser = StrOutputParser()

# Build RAG chain
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question" : lambda x : x
    } | prompt | model | parser
)

query = "Explain Query Optimization."
response = rag_chain.invoke(query)
print(response)
