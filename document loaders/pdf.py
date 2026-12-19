from langchain_community.document_loaders import PyPDFLoader
data = PyPDFLoader ("document loaders/DL_Sample.pdf")
docs = data. load()
print (docs [1])