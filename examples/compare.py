#!/usr/bin/env python3
"""
Comparison: RLM vs Standard LLM
Demonstrates the difference between RLM's code-based exploration
and standard LLM's direct context processing.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from rlm.core import RLM
from rlm.llm_client import LMStudioClient


def standard_llm_approach(query: str, context: str, max_context: int = 4000):
    """
    Standard LLM: Try to fit context directly into prompt.
    This will fail for long documents that exceed the context window.

    Args:
        query: Question to answer
        context: Full document text
        max_context: Maximum characters to include (simulates context limit)

    Returns:
        Answer from standard LLM approach
    """
    print("\n" + "="*70)
    print("STANDARD LLM APPROACH")
    print("="*70)
    print(f"Context length: {len(context):,} characters")
    print(f"Max context allowed: {max_context:,} characters")

    # Truncate context if too long
    if len(context) > max_context:
        truncated_context = context[:max_context]
        print(f"⚠️  WARNING: Context truncated to {max_context:,} characters!")
        print(f"   Lost {len(context) - max_context:,} characters of information")
    else:
        truncated_context = context
        print("✓ Context fits within limit")

    # Build simple prompt
    prompt = f"""Document:
{truncated_context}

Question: {query}

Please answer the question based on the document above."""

    # Call LLM directly
    client = LMStudioClient()
    print("\nQuerying LLM directly...")
    answer = client.generate(
        prompt,
        model="local-model",
        max_tokens=500,
        temperature=0.7
    )

    return answer


def rlm_approach(query: str, context: str, max_iterations: int = 10):
    """
    RLM Approach: Use code exploration to process arbitrarily long documents.

    Args:
        query: Question to answer
        context: Full document text (can be very long)
        max_iterations: Maximum exploration iterations

    Returns:
        Answer from RLM approach
    """
    print("\n" + "="*70)
    print("RLM APPROACH")
    print("="*70)
    print(f"Context length: {len(context):,} characters")
    print(f"Max iterations: {max_iterations}")
    print("✓ Can process full document through code exploration")

    # Initialize RLM
    rlm = RLM(
        root_model="local-model",
        sub_model="local-model",
        max_iterations=max_iterations,
        verbose=False  # Suppress detailed logs for cleaner comparison
    )

    print("\nExploring document with RLM...")
    answer = rlm.completion(query, context)

    return answer


def run_comparison(query: str, document_path: str):
    """
    Run both approaches and compare results.

    Args:
        query: Question to ask
        document_path: Path to document file
    """
    print("\n" + "="*70)
    print("RLM vs STANDARD LLM COMPARISON")
    print("="*70)
    print(f"Query: {query}")
    print(f"Document: {document_path}")

    # Load document
    context = Path(document_path).read_text(encoding='utf-8')

    # Run standard LLM
    try:
        standard_answer = standard_llm_approach(query, context, max_context=4000)
    except Exception as e:
        standard_answer = f"ERROR: {e}"

    # Run RLM
    try:
        rlm_answer = rlm_approach(query, context, max_iterations=10)
    except Exception as e:
        rlm_answer = f"ERROR: {e}"

    # Display results
    print("\n" + "="*70)
    print("RESULTS COMPARISON")
    print("="*70)

    print("\n📄 Standard LLM Answer:")
    print("-" * 70)
    print(standard_answer)

    print("\n🔄 RLM Answer:")
    print("-" * 70)
    print(rlm_answer)

    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)

    # Analyze differences
    print("\n✓ Standard LLM:")
    print("  - Fast and simple")
    print("  - Limited by context window")
    if len(context) > 4000:
        print("  - Lost information due to truncation")
        print("  - May miss critical details outside context window")
    else:
        print("  - Works well for short documents")

    print("\n✓ RLM:")
    print("  - Processes full document regardless of length")
    print("  - Can explore systematically with code")
    print("  - Slower but more thorough")
    print("  - Better for finding specific information in long texts")


def main():
    """Run comparison demo."""
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║              RLM vs Standard LLM Comparison Demo                 ║
    ║                                                                  ║
    ║  This demo compares:                                             ║
    ║    • Standard LLM: Direct context processing (limited)           ║
    ║    • RLM: Code-based exploration (unlimited context)             ║
    ║                                                                  ║
    ║  Make sure LM Studio is running with a model loaded!             ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    # Default test document
    document_path = Path(__file__).parent / "long_document.txt"

    if not document_path.exists():
        print(f"Error: {document_path} not found")
        print("Please run from the examples/ directory or provide a document path")
        return 1

    # Test queries
    queries = [
        "What is the secret code mentioned in the document?",
        "Who was the lead researcher on the expedition?",
        "What was the total budget for the project?",
    ]

    try:
        for i, query in enumerate(queries, 1):
            print(f"\n{'#'*70}")
            print(f"TEST {i}/{len(queries)}")
            print('#'*70)

            run_comparison(query, str(document_path))

            if i < len(queries):
                input("\nPress Enter to continue to next test...")

        print("\n" + "="*70)
        print("COMPARISON COMPLETED!")
        print("="*70)
        print("\nKey Takeaways:")
        print("• Standard LLM is fast but limited by context window")
        print("• RLM can process arbitrarily long documents through code exploration")
        print("• RLM is better for finding specific information in large texts")
        print("• Standard LLM works well for short documents within context limits")

    except KeyboardInterrupt:
        print("\n\nComparison interrupted by user")
        return 130
    except Exception as e:
        print(f"\n\nError during comparison: {e}")
        print("\nMake sure:")
        print("1. LM Studio is running")
        print("2. A model is loaded and server is started")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
