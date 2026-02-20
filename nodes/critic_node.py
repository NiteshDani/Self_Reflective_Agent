from core.llm import get_llm_model
from graph_workflow.state import GraphState, CriticOutput
from langchain_core.prompts import ChatPromptTemplate

# Defining the prompt
critic_template = '''
    You are a strict verification module in a Retrieval-Augmented Generation system.
    Your role is to EVALUATE, not improve, the response.
    You must judge the response ONLY using the retrieved documents.
    Do NOT use prior knowledge.
    Do NOT assume missing information.
    Do NOT rewrite or fix the response.

    Evaluation criteria:
    1. Factual correctness — Are all claims mentioned in the response is supported by the documents?
    2. Grounding — Does every important statement appear in or logically follow from the documents?
    3. Overconfidence — Does the response make claims stronger or broader than the documents justify?

    Decision rules:
    - If ALL major claims are supported, then verified is true
    - If ANY major claim is unsupported, hallucinated, or overgeneralized, then verified is false
    - If the response answers the question but the documents only partially support it, you MUST return verified is false

    Retrieved Documents:
    {documents}

    Response:
    {response}

    Return your judgment as structured output:
    - verified: true or false
    - critic: A concise explanation of why the response passed or failed
'''
critic_prompt = ChatPromptTemplate.from_template(critic_template)

# LLM model
llm = get_llm_model()
llm_with_structured_output = llm.with_structured_output(CriticOutput)

# Defining the critic node chain
critic_node_chain = critic_prompt | llm_with_structured_output

# Defining the critic node
def critic_node_action(state: GraphState) -> GraphState:
    '''Evaluates the model response based on the retrieved documents'''
    retrieved_documents = '\n\n'.join([document.page_content for document in state['documents']])
    response = critic_node_chain.invoke({'documents': retrieved_documents, 'response': state['draft_response']})
    return {
        'verified': response.verified,
        'critic': response.critic
    }