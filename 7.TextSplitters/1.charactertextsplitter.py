from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("RAG_Notes.pdf")
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separator=""
)

result = splitter.split_documents(docs)
print(result[1].page_content)
print(result[1].metadata)