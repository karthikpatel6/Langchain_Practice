from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("RAG_Notes.pdf")
docs = loader.load()
print(docs[0])