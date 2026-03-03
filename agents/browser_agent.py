
import os
from typing import Literal

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from deepagents import create_deep_agent

from services.llm_client.llm_client import LLMClient
from agents.prompts.browser_agent_prompt import BROWSER_AGENT_SYS_PROMPT

class BrowserAgent:

    browser_llm: str = os.getenv("DEEP_RESEARCHER_LLM", 'gpt-oss:20b')
    generation_llm: str = os.getenv("ROUTER_LLM", 'llama3.1:8b')
    tool_llm: str = os.getenv("TOOL_LLM", 'llama3.1:8b')

    def __init__(self, provider: Literal["ollama", "openai", "anthropic"], **values):
        self.llm_client = LLMClient()
        self.provider = provider
        self.language_model = os.getenv("DEFAULT_OLLAMA_MODEL", 'llama3.1:8b')
        self.mcp_client = MultiServerMCPClient({
            "playwright": {
                "transport": "stdio",
                "command": "npx",
                "args": [
                    "@playwright/mcp@latest"
                ]
            }
        })

    async def browser_agent_llm_f(self, query: str, context: str) -> str:
        mcp_tools = await self.mcp_client.get_tools()

        # Catch MCP tool exceptions gracefully and send error back to the agent
        for tool in mcp_tools:
            tool.handle_tool_error = True

        browser_llm = self.llm_client.init_ollama(
            model=self.browser_llm,
            temperature=0,
            reasoning=True,
            num_ctx=96000
        )
        browser_agent = create_deep_agent(
            model=browser_llm,
            tools=mcp_tools,
            system_prompt=BROWSER_AGENT_SYS_PROMPT
        )

        response = await browser_agent.ainvoke({
            "messages": [
                {
                    "role": "user",
                    "content": query,
                }
            ],
        })
        return response['messages'][-1].content

if __name__ == "__main__":
    browser_agent = BrowserAgent("ollama")
    response = browser_agent.browser_agent_llm_f("can you browser through https://www.uniqlo.com/uk/en/ and tell me what are the new arrivals for men?", "")
    print(response)



        