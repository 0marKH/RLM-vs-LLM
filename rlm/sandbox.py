import sys
from io import StringIO
from typing import Any, Dict
import re


class Sandbox:
    """
    Minimal sandbox for RLM code execution.
    The LLM will write code that operates on `context` variable.
    """

    def __init__(self, context: str):
        """
        Initialize sandbox with context document.

        Args:
            context: The full document text to explore
        """
        self.variables = {
            "context": context,
            "context_length": len(context),
            "results": {},  # Store intermediate results
        }
        self.output_buffer = []

    def execute(self, code: str) -> Dict[str, Any]:
        """
        Execute code and return results + stdout.

        Args:
            code: Python code string to execute

        Returns:
            Dictionary with:
                - success: bool indicating if execution succeeded
                - output: captured stdout
                - error: error message if failed
                - return_value: value of 'result', 'answer', 'output', or 'final' variable
        """

        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = StringIO()

        result = {"success": False, "output": "", "error": None, "return_value": None}

        try:
            # Create safe globals (restrict dangerous operations)
            safe_globals = {
                "__builtins__": {
                    "print": print,
                    "len": len,
                    "range": range,
                    "str": str,
                    "int": int,
                    "float": float,
                    "list": list,
                    "dict": dict,
                    "set": set,
                    "tuple": tuple,
                    "enumerate": enumerate,
                    "zip": zip,
                    "sorted": sorted,
                    "reversed": reversed,
                    "min": min,
                    "max": max,
                    "sum": sum,
                    "any": any,
                    "all": all,
                    "isinstance": isinstance,
                    "type": type,
                    "abs": abs,
                    "round": round,
                    "True": True,
                    "False": False,
                    "None": None,
                },
                "re": re,  # Allow regex for text processing
            }

            # Execute with access to our variables
            exec(code, safe_globals, self.variables)

            result["success"] = True
            result["output"] = sys.stdout.getvalue()

            # Check if there's a 'result' or 'answer' variable
            for key in ["result", "answer", "output", "final"]:
                if key in self.variables:
                    result["return_value"] = self.variables[key]
                    break

        except Exception as e:
            result["error"] = f"{type(e).__name__}: {str(e)}"

        finally:
            sys.stdout = old_stdout

        return result

    def get_context_preview(self, start: int = 0, length: int = 500) -> str:
        """
        Helper to peek at context.

        Args:
            start: Starting position
            length: Number of characters to return

        Returns:
            Substring of context
        """
        return self.variables["context"][start:start+length]
