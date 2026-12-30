from tool import build_tools

tools = build_tools()

agent = create_agent( # pass the tools and revise the system_prompt
        model=llm,
        tools=tools,
        system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
    )
