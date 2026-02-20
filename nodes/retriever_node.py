import os
from graph_workflow.state import GraphState
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Getting the vectorstore database object
def get_vectorstore_db():
    '''Returns the retriever object'''
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_file_dir)
    # Path to FAISS index
    faiss_path = os.path.join(project_root, "vectorstore_db")
    vectorstore_db = FAISS.load_local(
        folder_path=faiss_path,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore_db

# Defining the retriever node
def retriever_node_action(state: GraphState) -> GraphState:
    '''Retrieves the documents from the vectorstore database related to the user query'''
    vectorstore_db = get_vectorstore_db()
    retrieved_documents = []
    for question in state['sub_questions']:
        response = vectorstore_db.similarity_search(query=question, k=3)
        retrieved_documents.extend(response)
    return {
        'documents': retrieved_documents
    }