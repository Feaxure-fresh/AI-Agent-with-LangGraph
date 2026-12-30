# Create the Graph
workflow = StateGraph(MessagesState)
# Add Nodes to the Graph
workflow.add_node("process_files", process_file_attachments)
workflow.add_node("agent", invoke_agent)
# Define the Flow (Edges)
workflow.set_entry_point("process_files")  # Where to start
workflow.add_edge("process_files", "agent")  # Linear flow
workflow.add_edge("agent", END)  # End the workflow
