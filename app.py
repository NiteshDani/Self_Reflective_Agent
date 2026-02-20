import streamlit as st
from graph_workflow.workflow import build_graph_workflow

if "graph_workflow" not in st.session_state:
    st.session_state.graph_workflow = None

# Title of the project
st.title("Self-Reflective RAG Agent")

# User query
user_query = st.text_input("Ask any question")

if st.button(label="Run Agent"):
    if user_query:
        # Invoke the graph workflow
        with st.spinner("Running self-reflective agent..."):
            if st.session_state.graph_workflow is None:
                st.session_state.graph_workflow = build_graph_workflow()
            response = st.session_state.graph_workflow.invoke(
                {
                    "query": user_query
                }
            )
            # Output section
            st.subheader("Final Outcome:")
            if response.get("verified"):
                st.success("Answer Verified")
                st.write(response.get("draft_response"))
            else:
                st.warning("Agent Abstained or Answer Not Verified")
                st.write(response.get("draft_response", "No reliable answer could be generated."))

            with st.expander("Agent Reasoning Details:"):
                st.markdown("Sub-questions:")
                st.write(response.get("sub_questions"))

                st.markdown("Critic Feedback:")
                st.write(response.get("critic"))

                st.markdown("Iterations Used:")
                st.write(response.get("iteration"))
    else:
        st.info("Please enter a query to continue.")