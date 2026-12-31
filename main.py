import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver

from tool import build_tools


def build_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=model, temperature=0.2)

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs = {"model": model, "temperature": 0.2}
    if base_url and base_url.lower() != "none":
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)


def main():
    load_dotenv(dotenv_path="keys.env")

    tools = build_tools()
    llm = build_llm()

    checkpointer = MemorySaver()
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
        checkpointer=checkpointer,
    )
    session_id = "default"
    sessions = {session_id}
    while True:
        query = input(f"You[{session_id}]: ").strip()
        if not query:
            print("Please enter a question or type 'exit' to quit.")
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if query.startswith("/switch "):
            new_session = query.replace("/switch ", "", 1).strip()
            if not new_session:
                print("Usage: /switch <session_id>")
                continue
            session_id = new_session
            sessions.add(session_id)
            print(f"Switched to session: {session_id}")
            continue
        if query == "/sessions":
            print("Sessions:", ", ".join(sorted(sessions)))
            continue

        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=query)]}, config=config)
        messages = result.get("messages", [])
        if messages:
            print(f"Assistant: {messages[-1].content}")
        else:
            print("Assistant: No response returned.")


if __name__ == "__main__":
    main()
