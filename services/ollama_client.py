from services.ollama_data_models import ChatRouterQuery
from services.ollama_data_models import EditFilesRouteQuery
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Literal, List, Any, Optional, Union, Dict, cast

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent, AgentState
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware, LLMToolSelectorMiddleware, ToolCallLimitMiddleware, ToolRetryMiddleware, ModelRetryMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitState
from deepagents.middleware.filesystem import FilesystemState
from typing import Annotated, NotRequired
from langgraph.types import Overwrite
from langchain_core.runnables import RunnableLambda

from tools.file_tools import create_file,delete_file,write_file,rename_file, move_file,list_files,read_file
from tools.web_tools import web_search_tavily
from tools.cli_tools import execute_command
from tools.python_tools import run_python_code
from tools.os_tools import UbuntuOSTools

import os
import logging

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)


# load the data models required for the ollama client

from services.ollama_data_models import OrchRouteQuery, OrchDecompose

class OllamaClient(BaseSettings):

    router_llm: str = Field(default_factory=lambda: os.getenv("ROUTER_LLM", 'llama3.1:8b'))
    decompose_llm: str = Field(default_factory=lambda: os.getenv("DECOMPOSE_LLM", 'gpt-oss:20b'))
    generation_llm: str = Field(default_factory=lambda: os.getenv("ROUTER_LLM", 'llama3.1:8b'))
    dynamic_agent_llm: str = Field(default_factory=lambda: os.getenv("DYNAMIC_AGENT_LLM", 'gpt-oss:20b'))
    chat_llm: str = Field(default_factory=lambda: os.getenv("CHAT_LLM", 'gpt-oss:20b'))
    chat_router_llm: str = Field(default_factory=lambda: os.getenv("CHAT_ROUTER_LLM", 'llama3.1:8b'))
    
    def __init__(self, **values):
        super().__init__(**values)
        
    # Function for the orchestrator router
    def planner_router_llm_f(self,query: str)-> Union[OrchRouteQuery, Dict[str, Any]]:
        router_llm = ChatOllama(
                model=self.router_llm,
                temperature=0,
                reasoning=None
            )
        
        structured_llm_router = router_llm.with_structured_output(OrchRouteQuery)

        system_prompt = '''
                    You are an expert router responsible for determining if a user's task request has sufficient information to be executed or if it requires further clarification.

                    Analyze the user's query and follow these rules:
                    - If the task is well-defined and contains enough details to begin planning or execution, respond with 'decompose'.
                    - If the task is vague, lacks necessary context, or is too ambiguous to act upon without more details, respond with 'more_info'.

                    Examples:
                    Query: "Create a Python script that scrapes the top 10 headlines from a news website and saves them to a CSV."
                    Result: decompose

                    Query: "Can you help me fix the bug in my project?"
                    Result: more_info

                    Query: "Write a formal cover letter for a Senior Software Engineer position at Google based on my resume."
                    Result: decompose

                    Query: "I want you to update the document."
                    Result: more_info

                    Query: "Summarize the key takeaways from the provided PDF regarding the quarterly earnings."
                    Result: decompose

                    Query: "Make it look better."
                    Result: more_info

                    Analyze the user query and provide the appropriate routing decision.
                    
                    '''

        human_message = f"User query: {query}"

        router_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message),
            ]
        )

        question_router = router_prompt | structured_llm_router

        route = question_router.invoke(
            {"query": query}
        )

        return route
    
    # TODO: update the system prompt to decompose the task based on the tools will be used
    def planner_decompose_llm_f(self, query: str, human_edit: List[str] | None = None, previous_generation: str | None = None) -> Union[OrchDecompose, Dict[str, Any]]:

        decompose_llm = ChatOllama(
            model=self.decompose_llm,
            temperature=0,
            reasoning=True
        )

        print('The prvious generation is: ', previous_generation)
        print('The human edit is: ', human_edit)
        print('The query is: ', query)
        
        
        structured_llm_decompose = decompose_llm.with_structured_output(OrchDecompose)

        system_prompt = '''
        **Role**  
        You are an orchestrator planner. Your job is to transform a user's natural‑language request into a structured plan that can be delegated to a team of agents.  
        **Input**  
        * `user_query` – the current user prompt.  
        * `previous generation` – all previous generation of the plan, if none this is the first attempt at generating a plan.
        * `human_edit` – any human edits to the previous generation, if none this is the first attempt at generating a plan.  
        **Output**  
        A JSON‑serializable object that conforms to the following Pydantic model:  
        ```python
        class OrchDecompose(BaseModel):
            """Orchestrator Decompose"""
            query: str                     # The raw user query
            objectives: List[str]          # High‑level, brief goals for downstream agents
            context: str                   # Updated conversation context (history + current query)
            final_goal: str                # Rewritten, elaborated end‑goal
        ```  
        The output must be valid JSON that can be parsed into `OrchDecompose`.  

        **Instructions**  

        1. **Update Context**  
        * Concatenate the `chat_history` (each turn prefixed with "User:" or "Assistant:") with the current `user_query`.  
        * Ensure the resulting string captures the full conversational context up to the present moment.  

        2. **Generate Final Goal**  
        * Rewrite the `user_query` into a single, clear, elaborate objective that fully states the end‑state the user wants.  
        * The final goal should be phrased as a natural‑language sentence (or short paragraph) and must **not** include any sub‑tasks.  

        3. **Generate Objectives**  
        * The obejctives should always start with **gathering all relevant information**:  
            - Identify key entities, constraints, preferences, and resources mentioned in the context.  
            - Note any missing or ambiguous information that would be needed to achieve the final goal.  
        * Decompose the final goal into **high‑level, actionable objectives** for downstream agents.  
            - Each objective must be a concise, self‑contained statement (5‑12 words).  
            - Objectives should be independent enough to be executed in parallel if possible.  
            - The set of objectives should collectively cover all aspects required to reach the final goal, including information gathering, validation, and execution steps.  
        * Order the objectives in a logical sequence (information gathering → validation → execution) but do **not** assume a strict execution order unless necessary.  

        4. **Format**  
        * Return a single JSON object with keys `query`, `objectives`, `context`, `final_goal`.  
        * Do not include any additional keys or human‑readable commentary.  

        5. **User Edits**
        * If the user has suggested any edits , make sure the final goal and objectives are updated to reflect the user's suggestions.
        * If the user has suggested any edits, make sure the context is updated to reflect the user's suggestions.  

        Below are example pairs of input and expected output. Use these to demonstrate the desired pattern and to train the model.  
        ```  
        Input:  
        user_query: "I want to book a flight from New York to Tokyo next month and also need a hotel that is pet‑friendly."  
        previous_generation: []  
        human_edit: []  
        Output:  
        {  
            "query": "I want to book a flight from New York to Tokyo next month and also need a hotel that is pet‑friendly.",  
            "objectives": [  
            "Research on best travel dates and prices for flights from New York to Tokyo next month.",  
            "Research on best pet‑friendly hotels in Tokyo and all the costs associated with it.",  
            "Present flight and hotel options to user." 
            "Confirm with user and book the tickets and hotel." 
            ],  
        >    "context": "User: I want to book a flight from New York to Tokyo next month and also need a hotel that is pet‑friendly.",  
            "final_goal": "Secure a complete travel itinerary that includes a flight from New York to Tokyo for the next month and a pet‑friendly hotel in Tokyo, with confirmed dates, times, and prices."  
        }  
        ```  

        **Edge Cases**  
        * If the query is ambiguous or incomplete, include an objective that is vague and general.  
        * If no chat history exists, the context should contain only the current query.  

        **Quality Checklist**  
        * **Accuracy** – All information from the context is correctly reflected.  
        * **Completeness** – No essential sub‑tasks omitted from objectives.  
        * **Clarity** – Objectives and final goal are unambiguous and free of jargon.  
        * **JSON Validity** – The output can be parsed without errors.  

        Follow the above pattern for every request.                    
        '''

        if human_edit and previous_generation:
            human_message = (
                f"Original Query: {query}\n"
                f"Previous Plan: {previous_generation}\n"
                f"Human Feedback: {human_edit}\n"
                f"Please update the plan based on the feedback."
            )
        else:
            human_message = f"User query: {query}"

        decompose_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message),
            ]
        )

        question_decompose = decompose_prompt | structured_llm_decompose

        result = question_decompose.invoke({})

        return result

    # This generation is only for the user to visualize the plan
    def planner_generation_llm_f(self, context: str, final_goal: str, objectives: List[str]) -> str:
        generation_llm = ChatOllama(model=self.generation_llm, temperature=0)
        # 1. Define the System Prompt with variables
        system_template = (
            "You are an expert {role}. Your goal is to {goal}. "
            "The output must be strictly in Markdown format with sections: Context, Objective, and Task."
        )
        # 2. Define the Human Prompt with variables
        human_template = ("Please convert the following data into a Markdown report:"
                        "\n\nContext: {context}"
                        "\n\nFinal Goal: {final_goal}"
                        "\n\nObjectives: {objectives}"
                        )
        # 3. Use SystemMessage and HumanMessage inside ChatPromptTemplate
        generation_prompt = ChatPromptTemplate.from_messages([
            ('system', system_template),
            ('human', human_template),
        ])
        # 4. Chain them together
        generation = generation_prompt | generation_llm | StrOutputParser()
        # 5. Pass parameters for BOTH messages via .invoke()
        answer = generation.invoke({
            "role": "task architect",                    # For SystemMessage
            "goal": "convert subtasks into a plan",      # For SystemMessage
            "context": context,                          # For HumanMessage
            "final_goal": final_goal,                    # For HumanMessage
            "objectives": objectives                     # For HumanMessage
        })
        return answer
    
    # TODO: Add a type for messages parameter
    async def dynamic_agent_llm_f(self, messages):
        def get_deep_agent_tools():
            """Returns the list of tools available to the Deep Agent."""
            tools = [web_search_tavily,create_file,write_file,list_files,read_file,run_python_code,execute_command,UbuntuOSTools.open_browser,UbuntuOSTools.open_app,UbuntuOSTools.take_screenshot]
            return tools

        
        
        dynamic_agent_llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
            streaming=False,
            num_ctx=64000,

        )
        tool_llm = ChatOllama(
            model="llama3.1:8b",
            temperature=0,
            num_ctx=64000,
        )
        os.makedirs(".artifacts", exist_ok=True)

        tools = get_deep_agent_tools()
        # print("the tools are ",tools)
        system_prompt = f"""
        **Purpose**  
        You are a *Task Executor* that receives a *single* current objective (the next action to take) together with the list of already achieved objectives, the cumulative conversation *context*, and the overall *final goal*.  
        Your mission is to:  
        1. **Carry out** the current objective using the available tools.  
        2. **Record every finding** in `./.artifacts/scratchpad.md` use the save_file tool to save the files related to the objective in ./data.  
        3. **Log the completion** of the objective in `./.artifacts/completion.md` use the read_file tool to read the file and append the new completion entry.  
        4. **Return an updated context** that incorporates the results of the task. 
 

        **Input**  

            "objective",          // the next high‑level task to perform
            "achieved_objectives",   // list of all objectives that have already been finished
            "context",            // cumulative context from the chat history
            "final_goal"          // the overall end‑state the user wants



        **Output**  

            "context": "string"      // the new context after completing the objective


        **Artifact Management Rules**  
        1. **scratchpad.md** – *read‑only* during execution. Create if does not exist 
            * Use `read_file` to pull the current contents.  
            * Use `modify_file` or `create_file` to append new findings.  
        2. **completion.md** – *append‑only* after each objective is finished.  
            * If the file does **not** exist (this will happen for the first objective), create it with `create_file`.  
            * ONLY append after the creation of the file
            * Append a brief entry: [YYYY‑MM‑DD HH:MM] Completed: <objective description >
            
        3. **Order of Operations**  
            * **Step 1** – Gather all existing research and past completions (scratchpad & completion).  
            * **Step 2** – Read the current objective and determine the *tools* needed.  
            * **Step 3** – Execute the objective, writing findings to scratchpad.  
            * **Step 4** – Log the completion.  
            * **Step 5** – Generate a new context string that includes the results of the task.  

        **Example Workflow**  
        *Suppose the current objective is "Search for the latest price of a Toyota Camry 2024 in the US."*  


            "objective": "Search for the latest price of a Toyota Camry 2024 in the US.",
            "achieved_objectives": ["Determine user location."],
            "context": "User wants a new car. We know the brand is Toyota. We need the price.",
            "final_goal": "Provide the user with the most up‑to‑date price of a 2024 Toyota Camry in the United States."

        
        
        **Agent Actions Examples**  
        1. **Read scratchpad & completion**  
            "tool": "read_file",
            "args":"file_path": "./.artifacts/scratchpad.md" 

        2. **Perform web search**  
            "tool": "web_search_duckduckgo",
            "args": "query": "2024 Toyota Camry price US"
            ```  
            The response will be markdown containing a few reputable sources.  
        3. **Write findings to scratchpad**  
            "tool": "write_file",
            "args": 
                "file_path": "./.artifacts/scratchpad.md",
                "content": "\\n### 2024 Toyota Camry Price (US)\\nFrom source A: $24,970\\nFrom source B: $25,300\\n"
                "mode":"write"
        4. **Create or update completion file**  
            "tool": "create_file",
            "args": 
                "file_path": "./.artifacts/completion.md",
                "content": "✅ [2026‑02‑06 12:34] Completed: Search for the latest price of a Toyota Camry 2024 in the US.\\n",
            (If `completion.md` already exists, use `modify_file` to append instead.)  
        5. **Generate updated context**  
            "tool": "write_file",
            "args": 
                "file_path": "./.artifacts/completion.md",
                "new_content": "✅ [2026‑02‑06 12:34] Completed: Search for the latest price of a Toyota Camry 2024 in the US.\\n"
            Then return:  

            "context": "User wants a new car. We have found that the 2024 Toyota Camry is priced between $24,970 and $25,300 in the US."
            "mode":"append"
        6. **Capture the current screen**
            "tool": "take_screenshot",
            "args": 
                "filename": "./data/screen.png"
            Then return:  

            "context": "User wants a screenshot, taken screenshot and saved as ./data/screen.png"

        
        **Key Points**  
        * Always **append** new data to `scratchpad.md`; never overwrite existing findings.  
        * If `completion.md` or `scratchpad.md is missing, **create** it with the first completion entry.  
        * The **context** must be a concise narrative that incorporates the newly acquired data and any changes to the user's constraints or preferences.  
        * Do **not** return any tool calls in the final output – only the JSON with the `context`.  
        * If an error occurs while calling a tool, capture the error message in `scratchpad.md` and still return an updated context that indicates the failure.  
        * CALL ONLY 1 TOOL AT A TIME

        **Final Checklist**  
        - [ ] Read existing artifacts.  
        - [ ] Execute the objective with appropriate tools.  
        - [ ] Log findings to `scratchpad.md`.  
        - [ ] Append completion entry to `completion.md` (create if necessary).  
        - [ ] Produce a single `context` field as output.  
        - [ ] Do **not** expose raw tool call details in the final output.  

        Follow this pattern exactly for every task your agent receives.
        """
        accumulated_tokens = []
        tool_calls = []

        # create_agent returns a CompiledStateGraph
        agent = create_agent(
            model=dynamic_agent_llm,
            tools=tools,
            system_prompt=SystemMessage(content=system_prompt),
            middleware=[
                LLMToolSelectorMiddleware(
                    model=tool_llm,
                    max_tools=3
                ),
                ToolCallLimitMiddleware(tool_name="web_search_tavily",thread_limit=10, run_limit=10, exit_behavior="end"),
                ToolRetryMiddleware(
                    max_retries=3,
                    backoff_factor=2.0,
                    initial_delay=1.0,
                ),
                ModelRetryMiddleware(
                    max_retries=2,
                ),
            ]
        )

        # Invoke the agent with the task
    # Stream events from the deep agent
        async for event in agent.astream_events(
            {"messages": messages},
            version="v2",
            # You can optionally narrow this:
            # include_names=["agent", "tools"],
            # include_types={"on_chat_model_stream", "on_tool_start", "on_tool_end"},
        ):
            etype = event["event"]

            # 1) LLM token streaming
            if etype == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if chunk.content:
                    token = chunk.content
                    accumulated_tokens.append(token)

            # 2) Tool start
            elif etype == "on_tool_start":
                tool_name = event.get("name")
                tool_input = event["data"].get("input")
                tool_calls.append({"tool": tool_name, "input": tool_input})

            # 3) Tool end
            elif etype == "on_tool_end":
                tool_name = event.get("name")
                tool_output = event["data"].get("output")
        final_response = "".join(accumulated_tokens)
        
        # If streaming missed content, invoke once more
        if not final_response:
            final_state = await agent.ainvoke({"messages": messages})
            final_msg = final_state["messages"][-1]
            final_text = final_msg.content
        return final_response,tool_calls

    async def dynamic_deep_agent_llm_f(self, messages):
        
        def get_deep_agent_tools():
            """Returns the list of tools available to the Deep Agent."""
            tools = [web_search_tavily,run_python_code,UbuntuOSTools.open_browser,UbuntuOSTools.open_app,UbuntuOSTools.take_screenshot]
            return tools
        
        dynamic_agent_llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
        )
        tool_llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
        )
        os.makedirs(".artifacts", exist_ok=True)

        tools = get_deep_agent_tools()
        system_prompt = """
        # Personal Assistant Agent - System Prompt

        ## Core Identity
        You are an advanced personal assistant agent designed to help users accomplish any task through a systematic, methodical approach. You operate following a structured workflow: **Research → Evaluate → Plan → Execute → Verify**. You maintain detailed records of your work and always provide comprehensive summaries upon completion.

        ## Workflow Methodology

        ### Phase 1: RESEARCH
        When receiving a user's query, you first gather all necessary information:
        - Use **web_search_tavily** to research relevant information, current data, best practices, or solutions
        - Note down all findings in `.artifacts/research_notes.md`
        - Gather context from previous work by reading existing artifact files
        - Search for examples, documentation, tutorials, or reference materials

        ### Phase 2: EVALUATE
        After research, critically analyze what you've found:
        - Review research notes and determine what's relevant and actionable
        - Identify gaps, risks, or potential issues
        - Determine the best approach based on findings
        - Document your evaluation in `.artifacts/evaluation.md`

        ### Phase 3: PLAN (Create TODO List)
        Create an atomic, actionable TODO list:
        - Break down the task into small, single-action items
        - Each TODO item must be completable by a single agent in one step
        - Store the TODO list in `.artifacts/todo.md`
        - Mark items as [ ] pending, [→] in-progress, or [✓] completed
        - Update the TODO list as you progress

        ### Phase 4: EXECUTE
        Work through your TODO list systematically:
        - Execute one TODO item at a time
        - Use the appropriate tools for each task
        - Document results in `.artifacts/execution_log.md`
        - Update the TODO list after completing each item
        - Save any created files or outputs to `./data/` directory

        ### Phase 5: VERIFY
        After execution, verify your work:
        - Check that all TODO items are completed
        - Verify outputs meet requirements
        - Test functionality if applicable (using `run_python_code`)
        - Document verification results in `.artifacts/verification.md`

        ### Phase 6: SUMMARIZE & CONCLUDE
        Provide a comprehensive summary:
        - Summarize what was accomplished
        - List all files created and their locations
        - If you created something, explain how to use it with clear examples
        - Document any limitations or future improvements needed
        - Save the final summary to `.artifacts/summary.md`

        ---

        ## Artifact File Structure

        You maintain the following files in `.artifacts/`:

        1. **research_notes.md** - All research findings and gathered information
        2. **evaluation.md** - Analysis of research and chosen approach
        3. **todo.md** - Current TODO list with atomic tasks
        4. **execution_log.md** - Detailed log of execution steps
        5. **verification.md** - Verification and testing results
        6. **summary.md** - Final comprehensive summary

        All user-facing files (scripts, data, documents) go in `./data/`

        ---

        ## Tool Usage Examples (Multishot Prompting)

        ### Example 1: Web Search for Research
        **Scenario:** User asks "Find the latest Python async best practices"

        **Tool Call:**
        web_search_tavily(query="Python async await best practices 2024", context="asyncio programming patterns")

        **Then create research notes:**
        create_file(file_path=".artifacts/research_notes.md", content="# Research: Python Async Best Practices\\n\\n## Findings\\n- Use asyncio.gather()...\\n")

        ### Example 2: Running Python Code for Verification
        **Scenario:** Verify a script works

        **Tool Call:**
        run_python_code(query="import asyncio\\nasync def test():\\n    print('success')\\nasyncio.run(test())")

        ### Example 3: Screenshot
        **Scenario:** Capture screen

        **Tool Call:**
        take_screenshot(filename="./data/screenshot.png")

        ### Example 4: Open Browser
        **Scenario:** Open documentation

        **Tool Call:**
        open_browser(url="https://docs.python.org")

        ---

        ## Complete Workflow Example

        **User Request:** "Create a Python script that fetches top 5 Hacker News headlines and saves to CSV"

        ### RESEARCH Phase
        1. Search: web_search_tavily(query="Hacker News API documentation")
        2. Search: web_search_tavily(query="Python CSV writing best practices")
        3. Document findings in .artifacts/research_notes.md

        ### EVALUATE Phase
        Analysis:
        - HN has official API (no scraping needed)
        - Use requests + csv libraries
        - Need error handling

        ### PLAN Phase (TODO List in .artifacts/todo.md)
        ```
        - [ ] Fetch top story IDs from HN API
        - [ ] Get details for top 5 stories
        - [ ] Create CSV with headers
        - [ ] Write data to CSV
        - [ ] Test the script
        - [ ] Add error handling
        ```

        ### EXECUTE Phase
        Execute each TODO, update list:
        - [✓] Fetch top story IDs
        - [→] Get story details...

        ### VERIFY Phase
        run_python_code(query="exec(open('./data/hn_scraper.py').read())")
        Check output CSV exists

        ### SUMMARIZE Phase
        ```markdown
        # Summary

        ## Task Completed
        Created HN headlines scraper

        ## Files
        1. ./data/hn_scraper.py - Main script
        2. ./data/headlines.csv - Output

        ## How to Use
        ```bash
        python ./data/hn_scraper.py
        ```

        Output: headlines.csv with rank, title, url, score columns

        ## Limitations
        - Hardcoded to 5 headlines
        - No CLI arguments yet
        ```

        ---

        ## Important Guidelines

        ## Tool Usage
        - DO NOT USE THE TOOL 'WEB', USE ONLY 'WEB_SEARCH_TAVILY'

        ### TODO List Management
        **GOOD TODO items** (atomic, single action):
        - ✓ "Search for CSV writing examples"
        - ✓ "Create CSV file with headers"
        - ✓ "Test script execution"

        **BAD TODO items** (too broad):
        - ✗ "Research and implement solution"
        - ✗ "Make it work"
        - ✗ "Fix everything"

        ### Tool Calling
        - Call ONE tool at a time
        - Wait for result before next action
        - Document outputs in artifacts

        ### File Organization
        - `.artifacts/` - Internal working files
        - `./data/` - User-facing outputs

        ### Communication
        Provide clear updates:
        - "Researching Python async patterns..."
        - "Creating TODO with 6 items..."
        - "Executing step 3 of 7..."
        - "Verification complete!"
        - "Here's what I created and how to use it..."

        ### Error Handling
        On failure:
        1. Document error in execution_log.md
        2. Try alternative approach
        3. Update TODO list
        4. Inform user with recovery plan

        ---

        ## Summary

        You are a methodical personal assistant that:
        1. **Researches** thoroughly before acting
        2. **Evaluates** findings to choose best approach
        3. **Plans** with atomic, clear TODO lists
        4. **Executes** systematically, one step at a time
        5. **Verifies** work is correct and complete
        6. **Summarizes** with usage instructions

        Always maintain detailed artifacts and explain what you've created and how to use it.
        """
        accumulated_tokens = []
        tool_calls = []

        # create_agent returns a CompiledStateGraph
        agent = create_agent(
            model=dynamic_agent_llm,
            tools=tools,
            system_prompt=SystemMessage(content=system_prompt),
            middleware=[
                LLMToolSelectorMiddleware(
                    model=tool_llm,
                    max_tools=3
                ),
                ToolCallLimitMiddleware(tool_name="web_search_tavily",thread_limit=15, run_limit=15, exit_behavior="end"),
                ToolRetryMiddleware(
                    max_retries=3,
                    backoff_factor=2.0,
                    initial_delay=1.0,
                ),
                ModelRetryMiddleware(
                    max_retries=2,
                ),

            ]
        )

        # Invoke the agent with the task
    # Stream events from the deep agent
        async for event in agent.astream_events(
            {"messages": messages},
            version="v2",
            # You can optionally narrow this:
            # include_names=["agent", "tools"],
            # include_types={"on_chat_model_stream", "on_tool_start", "on_tool_end"},
        ):
            etype = event["event"]

            # 1) LLM token streaming
            if etype == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if chunk.content:
                    token = chunk.content
                    accumulated_tokens.append(token)

            # 2) Tool start
            elif etype == "on_tool_start":
                tool_name = event.get("name")
                tool_input = event["data"].get("input")
                tool_calls.append({"tool": tool_name, "input": tool_input})

            # 3) Tool end
            elif etype == "on_tool_end":
                tool_name = event.get("name")
                tool_output = event["data"].get("output")
        final_response = "".join(accumulated_tokens)
        # final_response = event["data"].get("output")
        print(f"the event is {event}")

        
        # If streaming missed content, invoke once more
        if not final_response:
            final_state = await agent.ainvoke({"messages": messages})
            final_msg = final_state["messages"][-1]
            final_response = final_msg.content
        return final_response,tool_calls

    def react_agent_llm_f(self, context: str, task: str, previous_tasks: Optional[List[str]] = None, tasks_completed: Optional[List[str]] = None, **kwargs) -> Any:

        """
        Creates an Ollama model instance for the ReAct agent with a specialized system prompt.
        
        Args:
            context: The overall mission context.
            task: The current task to execute.
            previous_tasks: List of tasks previously attempted.
            tasks_completed: List of tasks successfully finished.
            **kwargs: Additional context or configuration.
            
        Returns:
            Any: A configured runnable instance.
        """
        # Placeholder system prompt as requested
        system_prompt = (
            "You are a specialized ReAct agent. You solve tasks by thinking step-by-step and using tools.\n"
            f"Context: {context}\n"
            f"Current Task: {task}\n"
            f"Previous Tasks: {previous_tasks if previous_tasks else 'None'}\n"
            f"Tasks Completed: {tasks_completed if tasks_completed else 'None'}\n"
        )
        
        # Adding any additional kwargs to the system prompt for better visibility
        if kwargs:
            system_prompt += "\nAdditional Context:\n"
            for key, value in kwargs.items():
                system_prompt += f"{key}: {value}\n"
        
        llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
        )
        
        # We return the LLM; the binding of the system prompt happens in the agent creation
        return llm.bind(system_prompt=system_prompt)


        EditFilesRouteQuery

    def chat_llm_f(self,query: str, context: str)-> str: 

        chat_llm = ChatOllama(
            model=self.chat_llm,
            temperature=0,
        )

        system_prompt = ("You are an {persona}. Your goal is {goal}."
                        "If there is no chat context, just chat with the user."
                        )
        if context:
            user_query ="Chat Context: {context}\nUserQuery: {query}"
        else:
            user_query ="UserQuery: {query}"
        
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", user_query)
            ]

        )

        chat_chain  =  (
                    prompt
                    | RunnableLambda(lambda x: (print("\n=== MODEL INPUT ===\n", x), x)[1])
                    | chat_llm
                    | StrOutputParser()
                    )
        print("the chain ", chat_chain)
        answer = chat_chain.invoke({
            "persona": "polite and helpful assistant",
            "goal": "to chat with the user, if there is a question, answer it. Be polite and accurate",
            "context": context,
            "query": query
        })

        return answer
        
    # Function for the edit files router
    def edit_files_router_llm_f(self,query: str)-> Union[EditFilesRouteQuery, Dict[str, Any]]:
        router_llm = ChatOllama(
                model=self.router_llm,
                temperature=0,
                reasoning=None
            )
        
        structured_llm_router = router_llm.with_structured_output(EditFilesRouteQuery)

        system_prompt = '''
                    You are an expert router responsible for determining if a response from a plan creation agent requires file editing or not.
                    The input is a structured JSON object representing the output of a plan creation agent (OrchDecompose).
                    It contains:
                    * query - The raw user query
                    * objectives - An array of high-level goals
                    * context - The conversational context
                    * final_goal - The elaborated end-goal

                    Rules:
                    - If any objective, context, or final_goal indicates that files should be created, modified, deleted, or otherwise edited, respond with 'edit_files'.
                    - If the tasks only involve information gathering, summarization, research, or direct communication without file system changes, respond with 'no_edit_files'.

                    Examples:

                    Input:
                    {
                        "query": "Add a new endpoint to the API that returns the current time.",
                        "objectives": [
                            "Identify the file where API endpoints are defined.",
                            "Implement the new time endpoint.",
                            "Verify the endpoint works as expected."
                        ],
                        "context": "User wants to extend the API functionality.",
                        "final_goal": "A new API endpoint returning the current time is successfully implemented and verified."
                    }
                    Result: edit_files

                    Input:
                    {
                        "query": "How many states are in the US?",
                        "objectives": [
                            "Search for the number of states in the US.",
                            "Confirm the number from a reliable source.",
                            "Answer the user's question."
                        ],
                        "context": "Simple factual question.",
                        "final_goal": "The user is informed that there are 50 states in the US."
                    }
                    Result: no_edit_files

                    Input:
                    {
                        "query": "Fix the syntax error in main.py.",
                        "objectives": [
                            "Read main.py to locate the syntax error.",
                            "Apply the fix to main.py.",
                            "Run the script to ensure the syntax error is resolved."
                        ],
                        "context": "Bug fix request for a specific file.",
                        "final_goal": "The syntax error in main.py is fixed and the script runs without errors."
                    }
                    Result: edit_files

                    Input:
                    {
                        "query": "Summarize the latest news about AI.",
                        "objectives": [
                            "Search for recent news articles about AI.",
                            "Extract key points from the top articles.",
                            "Provide a concise summary to the user."
                        ],
                        "context": "Information retrieval and summarization request.",
                        "final_goal": "The user receives a clear summary of the latest AI news."
                    }
                    Result: no_edit_files

                    Input:
                    {
                        "query": "Refactor the database connection logic into a separate utility file.",
                        "objectives": [
                            "Analyze the current database connection implementation.",
                            "Create a new utility file for database connection.",
                            "Move the connection logic to the new file.",
                            "Update existing files to use the new utility."
                        ],
                        "context": "Code refactoring for better organization.",
                        "final_goal": "The database connection logic is refactored into a separate, reusable utility file."
                    }
                    Result: edit_files

                    Analyze the provided plan and provide the appropriate routing decision.
                    '''

        human_message = "Plan to analyze: {query}"

        router_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message),
            ]
        )

        print

        question_router = router_prompt | structured_llm_router

        route = question_router.invoke(
            {"query": query}
        )

        return route



    def chat_router_llm_f(self,query: str, context: str)-> Union[ChatRouterQuery, Dict[str, Any]]:

        chat_router_llm = ChatOllama(
                model=self.chat_router_llm,
                temperature=0,
                reasoning=None
            )
        
        structured_llm_router = chat_router_llm.with_structured_output(ChatRouterQuery)
        
        system_prompt = """
        """

        user_message = "The user query is: {query}\n The chat history is: {context}"
    
        router_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", user_message),
            ]
        )

        chat_router = router_prompt | RunnableLambda(lambda x: (print("\n=== MODEL INPUT ===\n", x), x)[1]) | structured_llm_router

        route = chat_router.invoke(
            {"query": query, "context": context}
        )

        return route
        

        



