import base64
import io
import re
import uuid
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import MessagesState, add_messages
from pypdf import PdfReader
from typing import Annotated, Optional, Tuple

from tool import build_tools
from main import build_llm

load_dotenv(dotenv_path="keys.env")

tools = build_tools()
llm = build_llm()


def _read_pdf_from_base64(data_b64: str, filename: str = "document.pdf") -> str:
    """Extract text from PDF sent as base64 (agent-chat-ui format)."""
    try:
        data = base64.b64decode(data_b64)
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                parts.append(f"--- Page {i} ---\n{text}")
        return "\n\n".join(parts) if parts else "[No text could be extracted from the PDF.]"
    except Exception as e:
        return f"[Error reading PDF {filename}: {str(e)}]"


def _is_chinese(text: str) -> bool:
    """Check if text contains Chinese characters."""
    if not text:
        return False
    # Check for Chinese characters (CJK Unified Ideographs)
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    return bool(chinese_pattern.search(text))


def _extract_length_requirement(text: str) -> Optional[Tuple[str, int]]:
    """
    Extract length requirement from Chinese text.
    Returns tuple (comparison_type, length) or None.
    comparison_type: 'less' (<), 'greater' (>), 'less_equal' (<=), 'greater_equal' (>=)
    """
    if not text:
        return None

    # Patterns to match: "小于100字", "大于50字", "不超过100字", "不少于50字", etc.
    patterns = [
        (r'小于(\d+)字', 'less'),
        (r'少于(\d+)字', 'less'),
        (r'不超过(\d+)字', 'less_equal'),
        (r'不大于(\d+)字', 'less_equal'),
        (r'大于(\d+)字', 'greater'),
        (r'多于(\d+)字', 'greater'),
        (r'不少于(\d+)字', 'greater_equal'),
        (r'不小于(\d+)字', 'greater_equal'),
        (r'等于(\d+)字', 'equal'),
        (r'(\d+)字以内', 'less_equal'),
        (r'(\d+)字以上', 'greater_equal'),
    ]

    for pattern, comp_type in patterns:
        match = re.search(pattern, text)
        if match:
            length = int(match.group(1))
            return (comp_type, length)

    return None


def _check_length(content: str, requirement: Tuple[str, int]) -> Tuple[bool, str]:
    """
    Check if content length meets requirement.
    Returns (meets_requirement, adjustment_prompt)
    """
    comp_type, target_length = requirement
    actual_length = len(content)

    meets = False
    if comp_type == 'less':
        meets = actual_length < target_length
    elif comp_type == 'less_equal':
        meets = actual_length <= target_length
    elif comp_type == 'greater':
        meets = actual_length > target_length
    elif comp_type == 'greater_equal':
        meets = actual_length >= target_length
    elif comp_type == 'equal':
        meets = actual_length == target_length

    if meets:
        return (True, "")

    # Generate explicit adjustment prompt based on comp_type
    if comp_type == 'less':
        return (False, f"请使用小于{target_length}字")
    elif comp_type == 'less_equal':
        return (False, f"请使用不超过{target_length}字")
    elif comp_type == 'greater':
        return (False, f"请使用大于{target_length}字")
    elif comp_type == 'greater_equal':
        return (False, f"请使用不少于{target_length}字")
    elif comp_type == 'equal':
        return (False, f"请使用等于{target_length}字")
    else:
        return (False, "请调整回答长度")


def process_file_attachments(state: Annotated[dict, add_messages]):
    """Process PDF attachments from base64: extract content and replace file blocks with text."""
    messages = state.get("messages", [])
    processed_messages = []

    for message in messages:
        if not isinstance(message, HumanMessage) or not isinstance(message.content, list):
            processed_messages.append(message)
            continue

        text_parts = []
        pdf_parts = []
        needs_processing = False

        for block in message.content:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type", "")
            if block_type == "text":
                if t := block.get("text"):
                    text_parts.append(str(t))
            elif block_type == "file":
                data_b64 = block.get("data")
                mime = block.get("mimeType", block.get("mime_type", "")) or ""
                filename = (block.get("metadata") or {}).get("filename") or (block.get("metadata") or {}).get("name") or "document.pdf"

                if isinstance(data_b64, str) and "pdf" in mime.lower():
                    needs_processing = True
                    pdf_parts.append(f"\n\n[PDF Content from {filename}]:\n{_read_pdf_from_base64(data_b64, filename)}")
                # Skip non-PDF files silently

        if needs_processing:
            combined = "".join(text_parts) + "".join(pdf_parts)
            processed_messages.append(HumanMessage(content=combined, id=getattr(message, "id", None)))
        else:
            processed_messages.append(message)

    return {"messages": processed_messages}


# Create the base agent
base_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful research assistant. Use the tools when they are useful. When PDF files are uploaded, their content will be automatically extracted and included in the conversation.",
)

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
            if "请使用" in str(msg_content) and "字" in str(msg_content):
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


def check_length(state: Annotated[dict, add_messages]):
    """
    Check if the last AI message meets length requirements.
    Only checks Chinese content. If not Chinese, returns as-is.
    Accumulates debug_info and hides intermediate responses.
    """
    messages = state.get("messages", [])

    # Count adjustment attempts - look for explicit prompts like "请使用不少于100字"
    adjustment_count = sum(1 for msg in messages
                          if isinstance(msg, HumanMessage) and
                          isinstance(msg.content, str) and
                          ("请使用" in msg.content and "字" in msg.content))

    # Maximum retry limit to prevent infinite loops
    MAX_RETRIES = 5

    # Find the last AI message
    last_ai_message = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_message = msg
            break

    if not last_ai_message:
        # No AI message yet, proceed to agent
        return state

    # Extract content from last AI message
    content = last_ai_message.content
    if isinstance(content, list):
        # Extract text from content list
        text_content = ""
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_content += str(block.get("text", ""))
            elif isinstance(block, str):
                text_content += block
        content = text_content
    else:
        content = str(content)

    # Remove any existing debug_info from content (in case of retries)
    # Split by debug_info marker to get clean content
    if "🔍 [长度检查调试信息]" in content:
        parts = content.split("🔍 [长度检查调试信息]")
        content = parts[0].strip()

    # Check if content is Chinese
    if not _is_chinese(content):
        # Not Chinese, return as-is
        return state

    # Find length requirement from human messages (skip adjustment prompts)
    length_requirement = None
    original_user_message = None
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
            if "请使用" in msg_content and "字" in msg_content:
                continue

            requirement = _extract_length_requirement(msg_content)
            if requirement:
                length_requirement = requirement
                original_user_message = msg
                break

    if not length_requirement:
        # No length requirement found, return as-is
        return state

    # Check length
    meets_requirement, adjustment_prompt = _check_length(content, length_requirement)

    # Prepare debugging information
    comp_type, target_length = length_requirement
    current_length = len(content)
    attempt_number = adjustment_count + 1

    # Format requirement description
    req_desc = {
        'less': f'小于{target_length}字',
        'less_equal': f'不超过{target_length}字',
        'greater': f'大于{target_length}字',
        'greater_equal': f'不少于{target_length}字',
        'equal': f'等于{target_length}字'
    }.get(comp_type, f'{comp_type} {target_length}字')

    # Create debugging info string (compact format)
    debug_info = f"🔍 [长度检查调试信息] 检查次数: 第 {attempt_number} 次 当前回答长度: {current_length} 字 目标要求: {req_desc} 状态: {'✓ 符合要求.' if meets_requirement else '✗ 需要调整'}"
    if not meets_requirement:
        debug_info += f" 调整指令: {adjustment_prompt}."
    debug_info += "\n"

    # Check if we've reached max retries or requirement is met
    is_final = meets_requirement or adjustment_count >= MAX_RETRIES

    if is_final:
        # This is the final check - collect all debug_info and create final message
        all_debug_info = []
        all_ai_contents = []

        # Collect debug_info and clean content from all AI messages
        for msg in messages:
            if isinstance(msg, AIMessage):
                msg_content = str(msg.content)

                # Extract clean content (remove debug_info if present)
                if "🔍 [长度检查调试信息]" in msg_content:
                    parts = msg_content.split("🔍 [长度检查调试信息]")
                    clean_content = parts[0].strip()
                    # Extract debug_info
                    for part in parts[1:]:
                        debug_line = "🔍 [长度检查调试信息]" + part.split("\n")[0]
                        all_debug_info.append(debug_line)
                else:
                    clean_content = msg_content.strip()

                # Store clean content (we'll use the last one)
                if clean_content:
                    all_ai_contents.append(clean_content)

        # Add current debug_info
        all_debug_info.append(debug_info.strip())

        # Use the last clean content (or current content if no previous ones)
        final_clean_content = content if not all_ai_contents else all_ai_contents[-1]

        # Build final messages list: ONLY keep original user message
        # Filter out ALL intermediate messages (AI responses, adjustment prompts, etc.)
        final_messages = []

        # Find and keep ONLY the original user message (the one with length requirement)
        for msg in messages:
            # Skip any message with do-not-render- prefix
            msg_id = getattr(msg, 'id', None) or ''
            if msg_id.startswith('do-not-render-'):
                continue

            # Keep ONLY the original user message (not adjustment prompts)
            if isinstance(msg, HumanMessage):
                msg_content = str(msg.content)
                if not ("请使用" in msg_content and "字" in msg_content):
                    final_messages.append(msg)
                    break  # Only keep the first original user message
            # Skip ALL AI messages - they'll be replaced by final one
            elif isinstance(msg, AIMessage):
                continue
            # Skip ToolMessages - we'll add our own
            elif isinstance(msg, ToolMessage):
                continue

        # Create tool call structure for debug info to display as Tool Result
        tool_call_id = f"call_{uuid.uuid4().hex[:12]}"

        # Create AIMessage with tool_call for length_check
        # This will show as a tool call in the UI
        ai_with_tool_call = AIMessage(
            content="",
            tool_calls=[{
                "id": tool_call_id,
                "name": "length_check",
                "args": {}
            }]
        )
        final_messages.append(ai_with_tool_call)

        # Create ToolMessage for debug info (will show as Tool Result in UI)
        debug_tool_result = "\n".join(all_debug_info)
        tool_message = ToolMessage(
            content=debug_tool_result,
            tool_call_id=tool_call_id,
            name="length_check"
        )
        final_messages.append(tool_message)

        # Add final AI message with clean content only
        final_messages.append(AIMessage(content=final_clean_content))

        return {"messages": final_messages}
    else:
        # Not final yet - hide intermediate messages and store debug_info
        updated_messages = []

        for msg in messages:
            # Replace the last AI message with a hidden version that includes debug_info
            if msg == last_ai_message:
                # Store debug_info appended to the message for later collection
                if isinstance(msg.content, str):
                    updated_content = msg.content + debug_info
                elif isinstance(msg.content, list):
                    updated_content = list(msg.content)
                    updated_content.append({"type": "text", "text": debug_info})
                else:
                    updated_content = str(msg.content) + debug_info

                # Hide intermediate AI message from UI by prefixing ID
                msg_id = getattr(msg, 'id', None) or f"ai-{uuid.uuid4().hex[:12]}"
                hidden_id = f"do-not-render-{msg_id}"
                # Replace the message with hidden version
                updated_messages.append(AIMessage(content=updated_content, id=hidden_id))
            else:
                # Keep other messages as-is, but also hide any that already have the prefix
                updated_messages.append(msg)

        # Add adjustment prompt - hide it from UI by prefixing ID
        adjustment_msg = HumanMessage(content=adjustment_prompt)
        adjustment_msg_id = getattr(adjustment_msg, 'id', None) or f"human-{uuid.uuid4().hex[:12]}"
        adjustment_msg.id = f"do-not-render-{adjustment_msg_id}"
        updated_messages.append(adjustment_msg)

        return {"messages": updated_messages}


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
            # Check if it's an explicit adjustment prompt (e.g., "请使用不少于100字")
            if "请使用" in content and "字" in content:
                return "continue"

    return "end"

# Create a wrapper graph that processes file attachments first
workflow = StateGraph(MessagesState)

# Add node to process file attachments
workflow.add_node("process_files", process_file_attachments)
# Add the agent invocation as a node
workflow.add_node("agent", invoke_agent)
# Add length check node
workflow.add_node("check_length", check_length)

# Set entry point
workflow.set_entry_point("process_files")
# After processing files, go to agent
workflow.add_edge("process_files", "agent")
# After agent, check length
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

# Compile the graph
graph = workflow.compile()
