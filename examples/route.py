def should_continue(state: Annotated[dict, add_messages]) -> str:
    """
    Determine if we should continue looping or end.
    Checks if the last message is a HumanMessage with explicit adjustment prompt
    that was added by check_length (i.e., comes right after an AIMessage).
    """
    messages = state.get("messages", [])
    if not messages or len(messages) < 2:
        return "end"

    last_message = messages[-1]
    second_last_message = messages[-2]

    # Check if last message is an explicit adjustment prompt and second last is an AI message
    # This indicates check_length added the adjustment prompt
    if isinstance(last_message, HumanMessage) and isinstance(second_last_message, AIMessage):
        content = last_message.content
        if isinstance(content, str):
            # Check if it's an explicit adjustment prompt (e.g., " 请使用不少于 100 字 ")
            if " 请使用 " in content and " 字 " in content:
                return "continue"

    return "end"

# Add length check node
workflow.add_node("check_length", check_length)
workflow.add_edge("agent", "check_length")

# Conditional edge: continue to agent if adjustment needed, otherwise end
workflow.add_conditional_edges(
    "check_length",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    }
)
