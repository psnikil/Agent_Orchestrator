from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from langchain_core.output_parsers import StrOutputParser
from RLM.data_models import RLMState
from RLM.utils import _extract_code, _format_state_summary, _get_safe_builtins, _create_llm_query_function
from RLM.prompt import ROOT_LLM_SYS_PROMPT
from services.llm_client.llm_client import LLMClient

def root_lm_node(state: RLMState) -> Dict[str, Any]:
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
    print("_____________in root lm node_____________")
    
    llm_client = LLMClient()
    llm = llm_client.init_ollama(
        model="qwen3:14b",
        temperature=0,
        reasoning=False,
        num_ctx=40000
    )
    system_prompt = ROOT_LLM_SYS_PROMPT + "\n" + "the size of the document is " + str(len(state.document_context))

    # Build prompt with history and state summary
    state_summary = _format_state_summary(state)
    
    prompt_messages = [
        ("system", system_prompt),
        ("human", state.original_prompt),
    ]
    
    # Add message history from state
    for msg in state.messages:
        if isinstance(msg, AIMessage):
             prompt_messages.append(("ai", msg.content))
        elif isinstance(msg, HumanMessage):
             # Avoid duplicating the original prompt if it's the first human message
             if msg.content != state.original_prompt:
                prompt_messages.append(("human", msg.content))

    if state_summary and state.current_iteration > 0:
        prompt_messages.append(("human", f"Current REPL state after iteration {state.current_iteration}:\n{state_summary}"))

    message_prompt = ChatPromptTemplate.from_messages(prompt_messages)
    
    root_llm = message_prompt | llm | StrOutputParser()
    
    # Get LLM response
    response = root_llm.invoke({})
    print("the response is", response)
    code = _extract_code(response)
    
    print("_____________END root lm node_____________")
    return {
        "messages": [AIMessage(content=response)],
        "last_generated_code": code,
        "root_api_calls": state.root_api_calls + 1
    }



def repl_executor_node(state: RLMState) -> Dict[str, Any]:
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
    print("_____________in repl executor node_____________")
    
    # Create execution namespace
    namespace = {
        "context": state.document_context,
        **state.repl_namespace,
        "__builtins__": _get_safe_builtins()
    }
    
    # Inject llm_query function
    namespace["llm_query"] = _create_llm_query_function(
        state.document_context,
        state
    )
    
    code = state.last_generated_code
    
    if not code:
        return {
            "last_execution_success": False,
            "last_execution_error": "No code generated",
            "last_execution_output": "Error: No code generated"
        }
    
    execution_logs = []
    messages_to_add = []
    new_repl_namespace = state.repl_namespace.copy()
    
    try:
        # Execute code
        exec(code, namespace)
        
        # Check if answer was set
        answer = namespace.get("answer")
        print('the answer is', answer)
        
        # Extract new/modified variables
        new_vars = {
            k: v for k, v in namespace.items()
            if not k.startswith("_") and k not in ["context", "llm_query", "__builtins__"]
        }
        
        new_repl_namespace.update(new_vars)
        last_execution_success = True
        last_execution_error = ""
        last_execution_output = str(answer) if answer else "Code executed"
        
        execution_logs.append({
            "iteration": state.current_iteration,
            "code": code,
            "success": True,
            "answer_set": answer is not None,
            "variables": list(new_vars.keys())
        })
        
    except Exception as e:
        last_execution_success = False
        last_execution_error = str(e)
        last_execution_output = f"Error: {str(e)}"
        
        execution_logs.append({
            "iteration": state.current_iteration,
            "code": code,
            "success": False,
            "error": str(e)
        })
    
    messages_to_add.append(
        HumanMessage(content=f"Execution result:\n{last_execution_output}")
    )
    
    print("____________________END repl executor node____________________")
    return {
        "repl_namespace": new_repl_namespace,
        "last_execution_success": last_execution_success,
        "last_execution_error": last_execution_error,
        "last_execution_output": last_execution_output,
        "execution_logs": state.execution_logs + execution_logs,
        "messages": messages_to_add
    }


def check_termination_node(state: RLMState) -> Dict[str, Any]:
    """
    CHECK TERMINATION NODE
    """
    print("____________________BEGIN check termination node____________________")
    current_iteration = state.current_iteration + 1
    
    updates = {"current_iteration": current_iteration}
    
    # Check if answer was set in REPL
    if state.repl_namespace.get("answer") is not None:
        updates.update({
            "is_finished": True,
            "final_answer": str(state.repl_namespace["answer"]),
            "termination_reason": "final_answer"
        })
        return updates
    
    # Check iteration limit
    if current_iteration >= state.max_iterations:
        updates.update({
            "is_finished": True,
            "final_answer": "Max iterations reached without finding answer",
            "termination_reason": "max_iterations"
        })
        return updates
    
    # Check for execution errors that prevent continuation
    if not state.last_execution_success and current_iteration > 1:
        # Allow 1 error, but stop on multiple
        updates.update({
            "is_finished": True,
            "final_answer": f"Execution error: {state.last_execution_error}",
            "termination_reason": "error"
        })
        return updates
    
    # Continue execution
    updates["is_finished"] = False
    print("____________________END check termination node____________________")
    return updates