from graph_workflow.state import GraphState

# Defining the maximum no. of iterations that would be allowed for refining/revising the response by LLM
MAX_ITERATIONS = 5

# Defining the decision node
def decision_node_action(state: GraphState) -> str:
    '''Based on the critic response, it decides what has to be done next'''
    iterations = state.get('iteration', 0)
    verified = state.get('verified', False)
    if verified:
        return "accept"
    elif iterations >= MAX_ITERATIONS:
        return "abstain"
    else:
        return "revise"