from langchain_community.document_loaders import CSVLoader

loader = CSVLoader("employees.csv")

docs = loader.load()

print(docs[1])