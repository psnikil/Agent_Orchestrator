from pydantic import BaseModel
from pydantic_settings import BaseSettings
from typing import Literal, List
from langchain_core.messages import SystemMessage, HumanMessage,AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
import os


from dotenv import load_dotenv
load_dotenv()


# load the data models required for the ollama client

from services.ollama_data_models import OrchRouteQuery, OrchDecompose

class OllamaClient(BaseSettings):
    router_llm: str = Field(default_factory=lambda: os.getenv("ROUTER_LLM", 'llama3.1:8b'))
    decompose_llm: str = Field(default_factory=lambda: os.getenv("DECOMPOSE_LLM", 'gpt-oss:20b'))
    generation_llm: str = Field(default_factory=lambda: os.getenv("ROUTER_LLM", 'llama3.1:8b'))
    
    def __init__(self, **values):
        super().__init__(**values)
        
    # Function for the orchestrator router
    def orch_router_llm_f(self,query: str)-> OrchRouteQuery:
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

    def orch_decompose_llm_f(self,query: str)-> OrchDecompose:
        decompose_llm = ChatOllama(
            model=self.decompose_llm,
            temperature=0,
            reasoning=True
        )
        
        structured_llm_decompose = decompose_llm.with_structured_output(OrchDecompose)

        system_prompt = '''
                    You are an expert task architect. Your goal is to take a user's request and decompose it into a series of clear, atomic, and executable subtasks. You must also extract the necessary context and define the final objective of the request.

                    Guidelines:
                    - Subtasks should be granular enough for an agent to execute without further decomposition.
                    - Context should capture relevant background information or constraints mentioned in the query.
                    - Objective should define what a successful completion of the request looks like.

                    Examples:

                    Query: "Create a Python script that scrapes the top 10 headlines from a news website and saves them to a CSV."
                    Result:
                    Subtasks: ["Select a target news website.", "Write a scraping script using BeautifulSoup or Scrapy.", "Implement logic to extract only the first 10 headlines.", "Format the data for CSV output.", "Save the results to a file named headlines.csv."]
                    Context: User requires a local data extraction tool for news headlines.
                    Objective: A functional Python script that produces a CSV file containing 10 headlines.

                    Query: "Write a formal cover letter for a Senior Software Engineer position at Google based on my resume."
                    Result:
                    Subtasks: ["Analyze the Google Senior SE job description for key requirements.", "Identify matching skills and experiences from the user's resume.", "Draft a formal introduction.", "Draft body paragraphs highlighting technical leadership and specific achievements.", "Compose a professional closing statement."]
                    Context: Professional job application for a high-level role at a specific tech company.
                    Objective: A tailored, professional cover letter ready for submission.

                    Query: "Summarize the key takeaways from the provided PDF regarding the quarterly earnings."
                    Result:
                    Subtasks: ["Parse the provided PDF document.", "Extract sections related to financial performance and quarterly earnings.", "Identify key metrics (revenue, growth, guidance).", "Synthesize the findings into a concise summary of takeaways."]
                    Context: Financial analysis of a specific company's quarterly performance based on a document.
                    Objective: A clear summary of the most important financial insights from the report.

                    Analyze the user query and provide the decomposition matching the requested schema.
                    
                    '''

        human_message = f"User query: {query}"

        decompose_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_message),
            ]
        )

        question_decompose = decompose_prompt | structured_llm_decompose

        route = question_decompose.invoke(
            {"query": query}
        )

        return route

    def orch_generation_llm_f(self,tasks: str)-> str:
        generation_llm = ChatOllama(
            model=self.generation_llm,
            temperature=0,
        )
        
        system_prompt = (
            "You are an expert content generator. Your goal is to take the provided structured "
            "input and convert it into a clean, professionally formatted Markdown document. "
            "Use appropriate headers, bullet points, and emphasis to ensure the information is clear and actionable."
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
