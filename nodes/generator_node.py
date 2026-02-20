from core.llm import get_llm_model
from graph_workflow.state import GraphState
from langchain_core.prompts import ChatPromptTemplate

# Defining the prompt
generator_template = '''
   You are a response generation module in a Retrieval-Augmented Generation system.
    Your task is to:
    - Use ONLY the provided documents
    - Do NOT use prior knowledge
    - If the documents do not contain enough information, say so clearly
    - Do NOT add assumptions or extra facts

    User Query:
    {query}

    Retrieved Documents:
    {documents}
'''
generator_prompt = ChatPromptTemplate.from_template(generator_template)

# LLM model
llm = get_llm_model()

# Defining the generator node chain
generator_node_chain = generator_prompt | llm

# Defining the generator node
def generator_node_action(state: GraphState) -> GraphState:
    '''Generates response based on the user query and retrieved documents'''
    retrieved_documents = '\n\n'.join([document.page_content for document in state['documents']])
    response = generator_node_chain.invoke({'query': state['query'], 'documents': retrieved_documents})
    return {
        'draft_response': response.content
    }