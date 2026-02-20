import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Loading the environment variables
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

# Loading the document from pdf files
pdf_loader = PyPDFDirectoryLoader(path="./data/papers")
pdf_docs = pdf_loader.load()

# Loading the documents from urls
web_urls = []
with open(file="./data/websites/urls.txt", mode='r') as file:
    urls = file.readlines()
    for url in urls:
        web_urls.append(url[:-1])
web_loader = WebBaseLoader(web_paths=web_urls)
web_docs = web_loader.load()

combined_docs =  pdf_docs + web_docs

# Splitting the documents
split_docs = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30).split_documents(combined_docs)

# Embed the documents
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Storing in the vectorstore database
vectorstore_db = FAISS.from_documents(documents=split_docs, embedding=embeddings)

current_file_dir = os.path.dirname(os.path.abspath(__file__))

# Directory where FAISS will be stored
faiss_dir = os.path.join(current_file_dir, "vectorstore_db")

# Ensure directory exists
os.makedirs(faiss_dir, exist_ok=True)

# Storing the vectorstore database locally
vectorstore_db.save_local(faiss_dir)