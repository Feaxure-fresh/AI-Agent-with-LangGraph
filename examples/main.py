import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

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

    llm = build_llm()

    query = input("Ask a question: ").strip()
    agent = create_agent(
        model=llm,
        system_prompt="You are a helpful research assistant.",
    )
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)
    else:
        print("No response returned.")

if __name__ == "__main__":
    main()
