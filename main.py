from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

data = PyPDFLoader("document loaders/DL_Sample.pdf")

docs = data.load()

template = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes the text."),
    ("human", "{data}")
])

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt = template.format_messages(data=docs[0].page_content)

result = model.invoke(prompt)

print(result.text)