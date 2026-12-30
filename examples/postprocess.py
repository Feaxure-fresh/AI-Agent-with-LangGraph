# Create a wrapper function to invoke the agent
def invoke_agent(state: Annotated[dict, add_messages]):
    """Invoke the base agent with the processed messages."""
    result = base_agent.invoke(state)

    # Immediately hide AI messages if there's a length requirement
    # This prevents them from showing in the UI before check_length processes them
    messages = result.get("messages", [])
    has_length_requirement = False

    # Check if any human message has a length requirement
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            msg_content = msg.content
            if isinstance(msg_content, list):
                text_content = ""
                for block in msg_content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_content += str(block.get("text", ""))
                    elif isinstance(block, str):
                        text_content += block
                msg_content = text_content
            else:
                msg_content = str(msg_content)

            # Skip adjustment prompts
            if " 请使用 " in str(msg_content) and " 字 " in str(msg_content):
                continue

            if _extract_length_requirement(str(msg_content)):
                has_length_requirement = True
                break

    # If there's a length requirement, hide ALL AI messages immediately
    # check_length will decide which ones to show in the final state
    if has_length_requirement:
        updated_messages = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                # Hide all AI messages - check_length will add the final one
                msg_id = getattr(msg, 'id', None) or f"ai-{uuid.uuid4().hex[:12]}"
                hidden_id = f"do-not-render-{msg_id}"
                # Preserve all attributes
                hidden_msg = AIMessage(
                    content=msg.content,
                    id=hidden_id,
                    tool_calls=getattr(msg, 'tool_calls', None),
                    response_metadata=getattr(msg, 'response_metadata', None)
                )
                updated_messages.append(hidden_msg)
            else:
                updated_messages.append(msg)
        return {"messages": updated_messages}

    return result
