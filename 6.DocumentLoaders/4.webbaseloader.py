from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGroq(model = "llama-3.3-70b-versatile")

prompt = PromptTemplate(
    template="Answer the following questions {question} from the following text {text}",
    input_variables=['question','text']
)
url = "https://www.designgurus.io/answers/detail/what-is-retrieval-augmented-generation-rag-and-why-is-it-important-for-building-question-answering-systems?gad_source=1&gad_campaignid=23163907085&gbraid=0AAAAADME9ypBqDttmDWdyIjHJF67Ojiep&gclid=CjwKCAjwtvvPBhBuEiwAPMijr-3jNFXH61JACOKsxPhy42Vxw1FQu2v3MA8lfAwFaRC_rSc7QZekzhoCmUgQAvD_BwE"

loader = WebBaseLoader(url)

docs = loader.load()
parser = StrOutputParser()

chain = prompt | model | parser
result = chain.invoke({"question" : "What is this article about and why is it important?", "text" : docs[0].page_content})

print(result)