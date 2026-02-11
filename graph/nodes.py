import json
from typing import Dict, Any, Literal
from graph.graph_data_models import GraphState, ReActState,ConversationState
from services.ollama_data_models import OrchDecompose
from services.ollama_client import OllamaClient
from langchain_core.messages import SystemMessage, BaseMessage,HumanMessage,AIMessage
import logging
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
logger = logging.getLogger("graph.nodes")

class Nodes:
    def __init__(self, state: ConversationState | None = None):
        self.ollama_client = OllamaClient()
        self.state = state

    # this node decpompoes the query and generates a plan
    def decompose_query(self, state: ConversationState) -> ConversationState:
        logger.info("--- ENTERING NODE: decompose_query ---")
        user_query = state["messages"][0].content
        human_edit = state["human_edits"]
        previous_gen = "\n".join([gen.content for gen in state["messages"] if isinstance(gen, AIMessage)])
        str_human_edit = [i.content for i in human_edit]
        decompose = self.ollama_client.planner_decompose_llm_f(
            query=user_query, 
            human_edit=str_human_edit, 
            previous_generation=previous_gen
        )

        agent_data = decompose.model_dump()

        state["final_goal"] = agent_data["final_goal"]
        state["objectives"] = agent_data["objectives"]
        state["completed_objectives"] = []
        state["current_objective"] = None
        
        # state["generation"] = json.dumps(decompose.model_dump())
        state["status"] = None
        logger.info("--- EXITING NODE: decompose_query ---")
        return state


    def generation(self,state:ConversationState)->ConversationState:
        logger.info("--- ENTERING NODE: generation ---")
        context = state["messages"]
        final_goal = state["final_goal"]
        objectives = state["objectives"]

        answer = self.ollama_client.planner_generation_llm_f(context, final_goal, objectives)

        # state["generation"] = answer
        # state["context"] += "\n [AI MESSAGE]: " + answer
        state["status"] = None
        logger.info("--- EXITING NODE: generation ---")
        return state

    # current does not do anything
    def ask_more_info(self, state: ConversationState) -> ConversationState:
        logger.info("--- ENTERING NODE: ask_more_info ---")
        print("\n[Assistant]: I need more information to process your request.")
        # TODO: find a better way than a brite force type cast
        if state["messages"][0].content == "":
            state["context"] = "\n [User Query]: " + str(state["messages"][-1].content)
        else:
            state["context"] += "\n [User Edit]: " + str(state["messages"][-1].content)
        logger.info("--- EXITING NODE: ask_more_info ---")
        return state

    def human_approval(self, state: ConversationState) -> ConversationState:
        
        logger.info("--- ENTERING NODE: human_approval ---")
        
        # Display the current decomposition
        try:
            print("\n--- Proposed Plan ---")

            print(f"Objective: {state['final_goal']}")
            print("Objectives:")
            for task in state['objectives']:
                print(f" - {task}")
            print(f"Context: {state['messages']}")
            print("----------------------")
        except Exception as e:
            print(f"\nError parsing plan for display: {e}")
            print(f"Raw Plan: {state['objectives']}")

        # Interrupt for human input
        # The value passed to resume() in the CLI will be returned here
        human_input = interrupt("Is this plan okay? (Type 'yes' to proceed, or provide edits)")
        
        if human_input.lower() == 'yes':
            state["status"] = "plan_ready"
        else:
            state["status"] = "human-edit"
            state["human_edits"] = [HumanMessage(content=human_input)]
            
        logger.info(f"--- HUMAN APPROVAL STATUS: {state['status']} ---")
        logger.info("--- EXITING NODE: human_approval ---")
        return state


    def react_agent_node(self, state: ReActState, config: RunnableConfig) -> Dict[str, Any]:

        """
        Node for the ReAct agent to call the model.
        """
        logger.info("--- ENTERING NODE: react_agent_node ---")
        llm = config.get("configurable", {}).get("llm")
        system_prompt = config.get("configurable", {}).get("system_prompt")
        
        if not llm:
            raise ValueError("LLM not found in config. Ensure it's passed via configurable.")

        messages = state["messages"]
        if system_prompt:
            # Prepend custom system prompt if provided
            messages = [SystemMessage(content=system_prompt)] + messages
        
        response = llm.invoke(messages)
        
        logger.info("--- EXITING NODE: react_agent_node ---")
        return {
            "messages": [response],
            "iterations": state.get("iterations", 0) + 1
        }

    async def dynamic_agent(self, state: ConversationState, config: RunnableConfig) -> ConversationState:
        """
        Node for the dynamic agent to call the model.
        """
        logger.info("--- ENTERING NODE: dynamic_agent_node ---")

        
        final_goal = state["final_goal"]
        agent_context = state["agent_context"]
        completed_objectives = state["completed_objectives"]
        objective = state["objectives"][len(completed_objectives)]
        # state['agent_loops'] += 1

        # logger.info(f"--- Agent Loop: {state['agent_loops']} ---")
        logger.info(f"--- Objective: {objective} ---")
        
        print("\n Objective: ", objective)
        state['current_objective'] = objective
        # brute forcing the context
        # state["context"] += "\n [AI AGENT MESSAGE]: " + agent_context
        agent_query = f"""
            context: {agent_context}
            My objective is:{final_goal}
            Previous tasks completed: {completed_objectives}
            Current task: {objective}
            follow the system prompt and save the files related to the objective in ./data
            Do not forget to save progress of objects in ./.artificats/completion.md and notes/findings in ./.artificats/scratchpad.md
            """
        messages = [
            HumanMessage(content=agent_query)
        ]

        final_response,tool_calls = await self.ollama_client.dynamic_agent_llm_f(
            messages=messages
        )
        print("\n Tool Calls: ", tool_calls)
        state["context"] += [AIMessage(content=final_response)]
        state["status"] = None
        state['completed_objectives'].append(objective)

        
        logger.info(f"--- Agent Response: {final_response} ---")
        logger.info("--- EXITING NODE: dynamic_agent_node ---")

        
        return state