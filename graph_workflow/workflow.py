from langgraph.graph import StateGraph, START, END
from nodes.planner_node import planner_node_action
from nodes.retriever_node import retriever_node_action
from nodes.generator_node import generator_node_action
from nodes.critic_node import critic_node_action
from nodes.decision_node import decision_node_action
from nodes.revision_node import revision_node_action
from graph_workflow.state import GraphState

# Building the graph workflow
def build_graph_workflow():
    '''Building the graph workflow'''
    graph_builder = StateGraph(GraphState)

    # Adding nodes to the graph
    graph_builder.add_node("planner", planner_node_action)
    graph_builder.add_node("retriever", retriever_node_action)
    graph_builder.add_node("generator", generator_node_action)
    graph_builder.add_node("critic", critic_node_action)
    graph_builder.add_node("revision", revision_node_action)

    # Adding edges to join these nodes and to create a workflow
    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "retriever")
    graph_builder.add_edge("retriever", "generator")
    graph_builder.add_edge("generator", "critic")
    graph_builder.add_conditional_edges(
        "critic",
        decision_node_action,
        {
            "accept": END,
            "abstain": END,
            "revise": "revision"
        }
    )
    graph_builder.add_edge("revision", "critic")

    # Compiling the graph
    return graph_builder.compile()