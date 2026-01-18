"""Core RLM implementation - orchestrates exploration and recursion."""

import re
from typing import Optional, Callable
from .sandbox import Sandbox
from .llm_client import LMStudioClient
from .prompts import SYSTEM_PROMPT, SUB_LLM_PROMPT


class RLM:
    """
    Recursive Language Model.
    Allows LLMs to process documents beyond their context window
    by exploring text through code execution.
    """

    def __init__(
        self,
        root_model: str = "local-model",
        sub_model: str = "local-model",
        max_iterations: int = 10,
        verbose: bool = True,
        base_url: str = "http://localhost:1234/v1"
    ):
        """
        Initialize RLM.

        Args:
            root_model: Model for orchestration and code generation (default: "local-model")
            sub_model: Model for sub-queries on chunks (can be same as root)
            max_iterations: Maximum exploration iterations
            verbose: Print detailed execution logs
            base_url: LM Studio API base URL
        """
        self.client = LMStudioClient(base_url=base_url)
        self.root_model = root_model
        self.sub_model = sub_model
        self.max_iterations = max_iterations
        self.verbose = verbose

    def completion(self, query: str, context: str) -> Optional[str]:
        """
        Main entry point - process query against long context.

        Args:
            query: User's question
            context: Full document text (can be very long)

        Returns:
            Answer to the query, or timeout message
        """

        # Initialize sandbox with context
        sandbox = Sandbox(context)

        # Add sub_llm function to sandbox
        def sub_llm(chunk: str, question: str) -> str:
            """
            Let the root model call smaller model on chunks.

            Args:
                chunk: Text segment to analyze
                question: Specific question about the chunk

            Returns:
                Answer from sub-model
            """
            prompt = SUB_LLM_PROMPT.format(chunk=chunk[:4000], question=question)
            return self.client.generate(prompt, model=self.sub_model, max_tokens=500)

        sandbox.variables["sub_llm"] = sub_llm

        # Build initial prompt
        conversation = [
            f"Context length: {len(context)} characters",
            f"Query: {query}",
            "Begin exploring the context to answer this query."
        ]

        for iteration in range(self.max_iterations):
            if self.verbose:
                print(f"\n{'='*50}")
                print(f"Iteration {iteration + 1}/{self.max_iterations}")
                print('='*50)

            # Get LLM response
            full_prompt = "\n\n".join(conversation)
            response = self.client.generate(
                full_prompt,
                model=self.root_model,
                system=SYSTEM_PROMPT,
                max_tokens=2048
            )

            if self.verbose:
                print(f"\nLLM Response:\n{response[:500]}...")

            # Extract code blocks
            code_blocks = re.findall(r'```python\n(.*?)```', response, re.DOTALL)

            if not code_blocks:
                # No code = model is done, extract answer
                if "answer" in response.lower():
                    return self._extract_final_answer(response)
                conversation.append(f"Assistant: {response}")
                conversation.append("Please write Python code to explore the context, or provide your final answer.")
                continue

            # Execute each code block
            executed_any = False
            for code in code_blocks:
                if self.verbose:
                    print(f"\nExecuting code:\n{code[:300]}...")

                result = sandbox.execute(code)
                executed_any = True

                if result["success"]:
                    output = result["output"] or "(no output)"
                    if self.verbose:
                        print(f"Output: {output[:500]}")

                    conversation.append(f"Assistant: {response}")
                    conversation.append(f"Code execution result:\n{output}")

                    # Check if we have a final answer
                    if result["return_value"]:
                        return str(result["return_value"])
                    if "answer" in sandbox.variables:
                        return str(sandbox.variables["answer"])
                else:
                    conversation.append(f"Code error: {result['error']}")
                    if self.verbose:
                        print(f"Error: {result['error']}")

            # If we executed code but got no answer, continue
            if executed_any and "answer" not in sandbox.variables:
                continue

        return "Max iterations reached without finding answer."

    def _extract_final_answer(self, response: str) -> str:
        """
        Try to extract the answer from the response.

        Args:
            response: LLM's text response

        Returns:
            Extracted answer or full response
        """
        # Look for common answer patterns
        patterns = [
            r"(?:final answer|answer is|conclusion)[:\s]*(.+?)(?:\n\n|$)",
            r"answer\s*=\s*[\"'](.+?)[\"']",
        ]
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()
        return response
