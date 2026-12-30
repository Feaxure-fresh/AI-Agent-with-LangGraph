from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool

def build_tools():
    """Return the tools used by the agent."""
    search = DuckDuckGoSearchRun()
    def internet_search(query: str) -> str:
        print("Using tool: internet_search")
        return search.run(query)

    internet_search_tool = Tool(
        name="internet_search",
        func=internet_search,
        description="Search the public internet for recent or broad information.",
    )

    wiki_api = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=1200)
    wiki = WikipediaQueryRun(api_wrapper=wiki_api)

    def wiki_search(query: str) -> str:
        print("Using tool: wiki_search")
        return wiki.run(query)

    wiki_tool = Tool(
        name="wiki_search",
        func=wiki_search,
        description="Search Wikipedia for concise topic summaries.",
    )

    return [wiki_tool, internet_search_tool]
