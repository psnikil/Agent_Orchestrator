
from langgraph.graph import StateGraph, START, END

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


from RLM.data_models import RLMState
from RLM.utils import _extract_code, _format_state_summary, _get_safe_builtins, _create_llm_query_function
from RLM.prompt import ROOT_LLM_SYS_PROMPT
from services.llm_client.llm_client import LLMClient

def root_lm_node(state: RLMState) -> RLMState:
    """
    ROOT LM NODE
    
    Responsible for:
    1. Analyzing current state and previous execution
    2. Deciding what code to generate next
    3. Generating Python code for REPL execution
    
    The generated code should:
    - Examine the 'context' variable
    - Optionally call llm_query() for recursive queries
    - Set the 'answer' variable when done
    
    Input state: previous execution results, REPL namespace
    Output state: last_generated_code, messages updated
    """
    llm_client = LLMClient()
    llm = llm_client.init_ollama(
        model="gpt-oss:20b",
        temperature=0,
        reasoning=True,
        num_ctx=96000
    )
    system_prompt = ROOT_LLM_SYS_PROMPT

    # Build conversation with history
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": state["original_prompt"]
        }
    ]
    
    # Add message history
    for msg in state["messages"]:
        messages.append(msg)
    
    # Add current REPL state summary
    state_summary = _format_state_summary(state)
    if state_summary and state["current_iteration"] > 0:
        messages.append({
            "role": "user",
            "content": f"Current REPL state after iteration {state['current_iteration']}:\n{state_summary}"
        })
    
    # Get LLM response
    response = llm.invoke(messages)
    code = _extract_code(response.content)
    
    # Update state
    state["messages"].append({
        "role": "assistant",
        "content": response.content
    })
    state["last_generated_code"] = code
    state["root_api_calls"] += 1
    
    return state



def repl_executor_node(state: RLMState) -> RLMState:
    """
    REPL EXECUTOR NODE
    
    Responsible for:
    1. Executing generated Python code in sandbox
    2. Managing REPL namespace
    3. Capturing execution results/errors
    4. Providing llm_query callback for recursive calls
    
    Input state: last_generated_code, repl_namespace
    Output state: updated namespace, execution_output, success status
    """
    
    # Create execution namespace
    namespace = {
        "context": state["document_context"],
        **state["repl_namespace"],  # Include variables from previous iterations
        "__builtins__": _get_safe_builtins()
    }
    
    #TODO: Add llm_query function (placeholder - would be replaced with actual callback)
    namespace["llm_query"] = _create_llm_query_function(
        state["document_context"],
        state
    )
    
    code = state["last_generated_code"]
    
    if not code:
        state["last_execution_success"] = False
        state["last_execution_error"] = "No code generated"
        state["last_execution_output"] = "Error: No code generated"
        return state
    
    try:
        # Execute code
        exec(code, namespace)
        
        # Check if answer was set
        answer = namespace.get("answer")
        
        # Extract new/modified variables
        new_vars = {
            k: v for k, v in namespace.items()
            if not k.startswith("_") and k not in ["context", "llm_query"]
        }
        
        state["repl_namespace"] = new_vars
        state["last_execution_success"] = True
        state["last_execution_error"] = ""
        state["last_execution_output"] = str(answer) if answer else "Code executed"
        
        # Log execution
        state["execution_logs"].append({
            "iteration": state["current_iteration"],
            "code": code,
            "success": True,
            "answer_set": answer is not None,
            "variables": list(new_vars.keys())
        })
        
    except Exception as e:
        state["last_execution_success"] = False
        state["last_execution_error"] = str(e)
        state["last_execution_output"] = f"Error: {str(e)}"
        
        state["execution_logs"].append({
            "iteration": state["current_iteration"],
            "code": code,
            "success": False,
            "error": str(e)
        })
    
    # Add result to message history
    state["messages"].append({
        "role": "user",
        "content": f"Execution result:\n{state['last_execution_output']}"
    })
    
    return state


def check_termination_node(state: RLMState) -> RLMState:
    """
    CHECK TERMINATION NODE
    
    Responsible for:
    1. Detecting if final answer has been found
    2. Checking iteration limits
    3. Determining if we should continue or terminate
    
    Sets: is_finished, final_answer, termination_reason
    """
    
    state["current_iteration"] += 1
    
    # Check if answer was set in REPL
    if state["repl_namespace"].get("answer") is not None:
        state["is_finished"] = True
        state["final_answer"] = str(state["repl_namespace"]["answer"])
        state["termination_reason"] = "final_answer"
        return state
    
    # Check iteration limit
    if state["current_iteration"] >= state["max_iterations"]:
        state["is_finished"] = True
        state["final_answer"] = "Max iterations reached without finding answer"
        state["termination_reason"] = "max_iterations"
        return state
    
    # Check for execution errors that prevent continuation
    if not state["last_execution_success"] and state["current_iteration"] > 1:
        # Allow 1 error, but stop on multiple
        state["is_finished"] = True
        state["final_answer"] = f"Execution error: {state['last_execution_error']}"
        state["termination_reason"] = "error"
        return state
    
    # Continue execution
    state["is_finished"] = False
    return state