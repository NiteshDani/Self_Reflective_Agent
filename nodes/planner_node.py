from core.llm import get_llm_model
from graph_workflow.state import GraphState
from langchain_core.prompts import ChatPromptTemplate

# Defining the prompt
planner_system_prompt = '''
    You are a query planning module for a Retrieval-Augmented Generation system.
    Your task is to:
    - Break the user query into 3-4 clear, atomic sub-questions
    - Each sub-question should be independently retrievable
    - Do NOT answer the question
    - Do NOT add explanations
    Output format:
    Return one sub-question per line.
'''
planner_prompt = ChatPromptTemplate.from_messages([
    ("system", planner_system_prompt),
    ("human", '{query}')
])

# LLM model
llm = get_llm_model()

# Defining the planner node chain
planner_node_chain = planner_prompt | llm

# Defining the planner node
def planner_node_action(state: GraphState) -> GraphState:
    '''Breaking down a user query into sub-questions'''
    response = planner_node_chain.invoke({'query': state['query']})
    sub_questions = [
        question.strip("- ").strip()
        for question in response.content.split("\n")
        if question.strip()
    ]
    return {
        'sub_questions': sub_questions,
        'iteration': 0
    }