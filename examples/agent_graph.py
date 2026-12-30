from dotenv import load_dotenv
from langchain.agents import create_agent

from tool import build_tools
from main import build_llm

load_dotenv(dotenv_path="keys.env")

tools = build_tools()
llm = build_llm()

graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
)
