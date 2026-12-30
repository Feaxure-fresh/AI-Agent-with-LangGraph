import base64
import io
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import MessagesState, add_messages
from pypdf import PdfReader
from typing import Annotated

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
    return result

# Create a wrapper graph that processes file attachments first
workflow = StateGraph(MessagesState)

# Add node to process file attachments
workflow.add_node("process_files", process_file_attachments)
# Add the agent invocation as a node
workflow.add_node("agent", invoke_agent)

# Set entry point
workflow.set_entry_point("process_files")
# After processing files, go to agent
workflow.add_edge("process_files", "agent")
# Agent returns the result with messages
workflow.add_edge("agent", END)

# Compile the graph
graph = workflow.compile()
