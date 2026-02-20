import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Loading the environment variable
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Defining the LLM model
llm = ChatGroq(model_name="llama-3.3-70b-versatile")

# Getter for the LLM model
def get_llm_model():
    '''Returns the llm model'''
    global llm
    if not llm:
        raise RuntimeError("LLM model does not exist")
    else:
        return llm