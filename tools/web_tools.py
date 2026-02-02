import os
from typing import Optional
from langchain_community.tools import BraveSearch, DuckDuckGoSearchResults, TavilySearchResults
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

def _optimize_query(query: str, context: Optional[str] = None) -> str:
    """
    Optimizes a search query using internal knowledge and context.
    Args:
        query: User query.
        context: Background context.
    Returns: Optimized search string.
    """
    llm = ChatOllama(
        model=os.getenv("ROUTER_LLM", "llama3.1:8b"),
        temperature=0,
    )
    
    system_prompt = (
        "You are an expert search engine optimizer. Your goal is to convert a user's query "
        "and provided context into a concise, effective search string for a search engine. "
        "Focus on keywords that will yield the most relevant technical or factual results. "
        "Output ONLY the optimized search string, no explanation."
    )
    
    human_message = f"Query: {query}\nContext: {context if context else 'No context provided.'}"
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_message),
    ])
    
    chain = prompt | llm | StrOutputParser()
    optimized_query = chain.invoke({})
    return optimized_query.strip().strip('"')

@tool
def web_search_brave(query: str, context: Optional[str] = None) -> str:
    """
    Search the web using Brave Search. Best for privacy and high-quality results.
    Args:
        query: Topic to search.
        context: Background context for optimization.
    Returns: Search snippets and links.
    """
    optimized_query = _optimize_query(query, context)
    brave = BraveSearch.from_api_key(api_key=os.getenv("BRAVE_SEARCH_API_KEY", ""))
    return brave.run(optimized_query)

@tool
def web_search_duckduckgo(query: str, context: Optional[str] = None) -> str:
    """
    Search the web using DuckDuckGo. Anonymous and fast general search.
    Args:
        query: Topic to search.
        context: Background context for optimization.
    Returns: Search snippets.
    """
    optimized_query = _optimize_query(query, context)
    ddg = DuckDuckGoSearchResults()
    return ddg.run(optimized_query)

@tool
def web_search_tavily(query: str, context: Optional[str] = None) -> str:
    """
    Search the web using Tavily. AI-optimized results specifically for agents.
    Args:
        query: Topic to search.
        context: Background context for optimization.
    Returns: Cleaned search results.
    """
    optimized_query = _optimize_query(query, context)
    tavily = TavilySearchResults(api_key=os.getenv("TAVILY_API_KEY", ""))
    return tavily.run(optimized_query)
