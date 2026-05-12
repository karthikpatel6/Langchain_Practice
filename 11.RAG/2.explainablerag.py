from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("RAG_Notes.pdf")
documents = loader.load()

from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap = 100,
)

docs = text_splitter.split_documents(documents)

from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

from langchain_chroma import Chroma
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="source_aware_rag"
)

query = "Explain the text related to Figure 4 on page 7"

retriever = vectorstore.similarity_search(
    query=query,
    k=3
)

context_text=""
sources = []

for i,doc in enumerate(retriever):
    page = doc.metadata.get('page','N/A')
    source = doc.metadata.get('source','PDF')

    context_text += f"\n Chunk {i+1}:\n {doc.page_content}\n"
    sources.append({
        "chunk" : i+1,
        "page" : page,
        "source" : source,
        "content" : doc.page_content
    })

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGroq(
    model="llama-3.3-70b-versatile"
)

prompt = PromptTemplate(
    template="""
    You are an AI assistant.
    Answer the question ONLY using the provided context.
    Also mention:
    1. Which retrieved chunk was used
    2. The page number where the information was found

    context : {context}
    question : {question}
    """,
    input_variables=['context','question']
)
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({
    "context" : context_text,
    "question" : query
})

print(result)

for src in sources:
    print(f"Chunk : {src['chunk']} | Page: {src['page']}")
    print(src['content'])
    print("--------------------------------------------------------------")
