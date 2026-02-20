from core.llm import get_llm_model
from graph_workflow.state import GraphState
from langchain_core.prompts import ChatPromptTemplate

# Defining the prompt
revision_template = '''
   You are a revision module in a Retrieval-Augmented Generation system.
    Your task is to:
    - Revise the draft answer strictly based on the critic feedback
    - Use ONLY the information already present in the retrieved documents
    - Do NOT introduce new facts or assumptions
    - If the critic indicates missing evidence, remove or soften unsupported claims

    Draft Response:
    {draft_response}

    Critic Feedback:
    {critic}

    Retrieved Documents:
    {documents}
'''
revision_prompt = ChatPromptTemplate.from_template(revision_template)

# LLM model
llm = get_llm_model()

# Defining the revision node chain
revision_node_chain = revision_prompt | llm

# Defining the revision node
def revision_node_action(state: GraphState) -> GraphState:
    '''Generates a revised response based on the draft response and critic given'''
    iteration = state['iteration'] + 1
    retrieved_documents = '\n\n'.join([document.page_content for document in state['documents']])
    response = revision_node_chain.invoke({
        'draft_response': state['draft_response'], 
        'critic': state['critic'],
        'documents': retrieved_documents
    })
    return {
        'draft_response': response.content,
        'iteration': iteration
    }