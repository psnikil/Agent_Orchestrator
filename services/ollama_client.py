from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Literal, List, Any, Optional, Union, Dict

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware,LLMToolSelectorMiddleware

from tools.file_tools import create_file,delete_file,modify_file,rename_file, move_file,list_files,read_file
from tools.web_tools import web_search_duckduckgo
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
    dynamic_agent_llm: str = Field(default_factory=lambda: os.getenv("DYNAMIC_AGENT_LLM", 'llama3.1:8b'))
    
    def __init__(self, **values):
        super().__init__(**values)
        
    # Function for the orchestrator router
    def orch_router_llm_f(self,query: str)-> Union[OrchRouteQuery, Dict[str, Any]]:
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

    def orch_decompose_llm_f(self, query: str, human_edit: str | None = None, previous_generation: str | None = None) -> Union[OrchDecompose, Dict[str, Any]]:

        decompose_llm = ChatOllama(
            model=self.decompose_llm,
            temperature=0,
            reasoning=True
        )
        
        structured_llm_decompose = decompose_llm.with_structured_output(OrchDecompose)

        system_prompt = '''
        **Role**  
        You are an orchestrator planner. Your job is to transform a user’s natural‑language request into a structured plan that can be delegated to a team of agents.  
        **Input**  
        * `user_query` – the current user prompt.  
        * `chat_history` – a list of previous user/assistant turns (if any).  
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
        * Concatenate the `chat_history` (each turn prefixed with “User:” or “Assistant:”) with the current `user_query`.  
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

        Below are example pairs of input and expected output. Use these to demonstrate the desired pattern and to train the model.  
        ```  
        Input:  
        user_query: "I want to book a flight from New York to Tokyo next month and also need a hotel that is pet‑friendly."  
        chat_history: []  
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

    def orch_generation_llm_f(self,tasks: str)-> str:
        generation_llm = ChatOllama(
            model=self.generation_llm,
            temperature=0,
        )
        
        system_prompt = (
            "You are an expert task architect. Your goal is to convert structured subtasks into a concise agent execution plan. "
            "The output must be strictly in Markdown format with the following sections:\n"
            "- **Context**: Brief background and constraints.\n"
            "- **Objective**: The clear final goal.\n"
            "- **Task**: Granular objectives for the agent(s) to execute.\n"
            "Keep the output professional, to the point, and avoid verbosity."
        )

        human_message = f"Please convert the following data into a Markdown report:\n\n{tasks}"
        generation_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message),
            ]
        )

        generation = generation_prompt | generation_llm | StrOutputParser()

        answer = generation.invoke(
            {"tasks": tasks}
        )

        return answer

    def dynamic_agent_llm_f(self, context:str, objective:str, final_goal:str, achieved_objectives:List[str])-> str:
        dynamic_agent_llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
        )
        tool_llm = ChatOllama(
            model="llama3.1:8b",
            temperature=0,
        )
        os.makedirs(".artifacts", exist_ok=True)

        tools = [web_search_duckduckgo,create_file,modify_file,list_files,read_file,run_python_code,execute_command,UbuntuOSTools.open_browser,UbuntuOSTools.open_app,UbuntuOSTools.take_screenshot]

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
            * Append a brief entry: [YYYY‑MM‑DD HH:MM] Completed: <objective description 
            
        3. **Order of Operations**  
            * **Step 1** – Gather all existing research and past completions (scratchpad & completion).  
            * **Step 2** – Read the current objective and determine the *tools* needed.  
            * **Step 3** – Execute the objective, writing findings to scratchpad.  
            * **Step 4** – Log the completion.  
            * **Step 5** – Generate a new context string that includes the results of the task.  

        **Example Workflow**  
        *Suppose the current objective is “Search for the latest price of a Toyota Camry 2024 in the US.”*  
        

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
            "tool": "modify_file",
            "args": 
                "file_path": "./.artifacts/scratchpad.md",
                "content": "\n### 2024 Toyota Camry Price (US)\nFrom source A: $24,970\nFrom source B: $25,300\n"
        4. **Create or update completion file**  
            "tool": "create_file",
            "args": 
                "file_path": "./.artifacts/completion.md",
                "content": "✅ [2026‑02‑06 12:34] Completed: Search for the latest price of a Toyota Camry 2024 in the US.\n",
                "mode":"write"
            (If `completion.md` already exists, use `modify_file` to append instead.)  
        5. **Generate updated context**  
            "tool": "modify_file",
            "args": 
                "file_path": "./.artifacts/completion.md",
                "new_content": "✅ [2026‑02‑06 12:34] Completed: Search for the latest price of a Toyota Camry 2024 in the US.\n"
            Then return:  

            "context": "User wants a new car. We have found that the 2024 Toyota Camry is priced between $24,970 and $25,300 in the US."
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

        # create_agent returns a CompiledStateGraph
        agent = create_agent(
            model=dynamic_agent_llm,
            tools=tools,
            system_prompt=system_prompt,
            middleware=[
                LLMToolSelectorMiddleware(
                    model=tool_llm,
                    max_tools=3,
                    always_include=["read_file","create_file"],
                ),
            ]
        )

        # Invoke the agent with the task
        final_result = ""
        for step in agent.stream(
            {"messages": [HumanMessage(content=f"""
            context: {context}
            My objective is:{final_goal}
            Previous tasks completed: {achieved_objectives}
            Current task: {objective}
            follow the system prompt and save the files related to the objective in ./data
            Do not forget to save progress of objects in ./.artificats/completion.md and notes/findings in ./.artificats/scratchpad.md
            """)]}
        ):
            logger.info(f"the step is {step}")
            for node_name, output in step.items():
                logger.info(f"\n--- Node: {node_name} ---")
                
                if output and "messages" in output:
                    last_msg = output["messages"][-1]
                    if hasattr(last_msg, 'pretty_repr'):
                         logger.info(f"Message: {last_msg.pretty_repr()}")
                    else:
                         logger.info(f"Message: {last_msg}")
                    final_result = last_msg.content
                else:
                    logger.info(f"Node {node_name} returned no messages (likely a middleware or internal node).")
        print(f'the raw output is {final_result}')
        return final_result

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


