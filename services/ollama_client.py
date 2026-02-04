from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Literal, List, Any, Optional, Union, Dict

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from tools.file_tools import create_file, delete_file, modify_file, rename_file, move_file, list_files
import os


from dotenv import load_dotenv
load_dotenv()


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
                    You are an expert task architect. Your goal is to decompose a user request into a series of clear, atomic, and executable subtasks.

                    Instructions:
                    - Decompose the request into granular, executable subtasks.
                    - Capture relevant background information and constraints in the context field.
                    - Define a clear final objective.
                    - If human feedback is provided, refine the previous plan accordingly.

                    Examples:
                    
                    Example 1:
                    Query: "Create a Python script that scrapes news headlines and saves them to a CSV."
                    Success: {
                        "query": "Create a Python script that scrapes news headlines and saves them to a CSV.",
                        "subtasks": ["Identify target news URL", "Script with BeautifulSoup", "Extract headlines", "Write to headlines.csv"],
                        "context": "Local scraper for headlines.",
                        "objective": "A functional script producing a CSV."
                    }

                    Example 2:
                    Query: "Write a cover letter for a Senior Developer role at Google."
                    Success: {
                        "query": "Write a cover letter for a Senior Developer role at Google.",
                        "subtasks": ["Analyze JD", "Draft intro", "Highlight leadership in body", "Call to action"],
                        "context": "Professional application for Google.",
                        "objective": "A tailored cover letter."
                    }

                    Example 3 (Refinement):
                    Query: "Summarize the earnings report."
                    Previous Plan: {"subtasks": ["Download PDF", "Extract text"], ...}
                    Feedback: "Also compare with last year's report."
                    Success: {
                        "query": "Summarize the earnings report.",
                        "subtasks": ["Download PDF", "Extract text", "Identify previous year data", "Generate comparison"],
                        "context": "Comparative financial summary.",
                        "objective": "A summary with year-over-year comparison."
                    }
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

    def dynamic_agent_llm_f(self, context:str, objective:str, task:str)-> str:
        dynamic_agent_llm = ChatOllama(
            model=self.dynamic_agent_llm,
            temperature=0,
        )
        
        tools = [create_file, delete_file, modify_file, rename_file, move_file, list_files]

        system_prompt = (
            "You are a versatile AI agent that dynamically adapts its capabilities and expertise based on the provided mission parameters.\n"
            f"Context: {context}\n"
            f"Overall Objective: {objective}\n\n"
            "Your goal is to execute the assigned task provided in the user message. "
            "You have access to file modification tools. Use them if necessary to fulfill the task. "
            "Provide a concise, professional, and accurate response once the task is complete."
        )

        # create_agent returns a CompiledStateGraph
        agent = create_agent(
            model=dynamic_agent_llm,
            tools=tools,
            system_prompt=system_prompt
        )

        # Invoke the agent with the task
        result = agent.invoke({"messages": [("user", task)]})

        # The result typically contains a list of messages; we want the last AIMessage content
        if "messages" in result and result["messages"]:
            last_msg = result["messages"][-1]
            if isinstance(last_msg, AIMessage):
                return last_msg.content
            return str(last_msg)
        
        return str(result)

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


