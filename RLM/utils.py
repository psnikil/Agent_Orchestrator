from typing import Optional,List
import re
import time
from services.llm_client.llm_client import LLMClient

from RLM.data_models import RLMState

def _extract_code(text: str) -> str:
    """Extract Python code blocks from LLM response"""
    
    # Try markdown Python code blocks
    pattern = r"```python\n(.*?)\n```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0]
    
    # Try generic code blocks
    pattern = r"```\n(.*?)\n```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0]
    
    return ""


def _format_state_summary(state: RLMState) -> str:
    """Format REPL state for display to LM"""
    
    summary_parts = []
    
    # Show REPL variables
    if state.repl_namespace:
        summary_parts.append("REPL Variables:")
        for key, value in state.repl_namespace.items():
            if isinstance(value, str):
                preview = value[:100] + "..." if len(value) > 100 else value
                summary_parts.append(f"  {key} = \"{preview}\"")
            elif isinstance(value, (list, dict)):
                summary_parts.append(f"  {key} = {type(value).__name__}(len={len(value)})")
            else:
                summary_parts.append(f"  {key} = {type(value).__name__}")
    
    # Show last execution result
    if state.last_execution_output:
        summary_parts.append(f"\nLast Output: {state.last_execution_output[:200]}")
    
    if state.last_execution_error:
        summary_parts.append(f"\nLast Error: {state.last_execution_error}")
    
    return "\n".join(summary_parts) if summary_parts else ""


def _get_safe_builtins() -> dict:
    """Get safe subset of Python builtins for REPL"""
    return {
        "len": len,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "reversed": reversed,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "print": print,
        "open": open,
        "Exception": Exception,
    }


def _create_llm_query_function(context: str, state: RLMState):
    """
    Create llm_query function for use in REPL
    """
    
    def llm_query(query: str, context_subset: Optional[str] = None) -> str:
        """Recursive LM query function"""
        print("_______________In Sub LLM________________")
        effective_context = context_subset or context

        llm_client = LLMClient()
        llm = llm_client.init_ollama(
            model="qwen3:14b",
            temperature=0,
            reasoning=False,
            num_ctx=40000
        )
        
        response = llm.invoke([
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer the following question about the provided context."
            },
            {
                "role": "user",
                "content": f"Context:\n{effective_context}\n\nQuestion: {query}"
            }
        ])
        
        # In a real LangGraph setup with Pydantic, we'd need a way to bubble this up
        # For now, we update the state object directly since it's passed by reference
        state.sub_api_calls += 1
        print("_______________End Sub LLM_______________")
        return response.content
    
    return llm_query

def create_initial_state(
    prompt: str,
    context: str | List[str],
    max_iterations: int = 10
    ) -> RLMState:
        """Create initial RLMState for graph execution"""
        return RLMState(
            original_prompt=prompt,
            document_context=context,
            current_iteration=0,
            max_iterations=max_iterations,
            last_generated_code="",
            last_execution_output="",
            last_execution_success=True,
            last_execution_error="",
            repl_namespace={},
            is_finished=False,
            final_answer="",
            termination_reason=None,
            execution_logs=[],
            root_api_calls=0,
            sub_api_calls=0,
            total_tokens=0,
            start_time=time.time()
        )