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
            print(f"Switched to session: {session_id}")
            continue

        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=query)]}, config=config)
        messages = result.get("messages", [])
        if messages:
            print(f"Assistant: {messages[-1].content}")
        else:
            print("Assistant: No response returned.")
