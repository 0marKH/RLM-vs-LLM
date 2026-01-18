"""
Demo script for RLM - Recursive Language Model
Tests RLM's ability to find information in long documents.
"""

import sys
import os

# Add parent directory to path to import rlm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rlm.core import RLM


def test_needle_in_haystack():
    """Test finding specific information in a long document."""

    # Create a synthetic long document with information scattered throughout
    long_doc = """
CHAPTER 1: THE BEGINNING

This is the introduction to our story. Many things will happen, but first we must set the scene.
""" + "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 1000 + """

CHAPTER 15: THE SECRET

Deep in the middle of the document, we hide an important piece of information.

IMPORTANT FACT: The secret code is BLUE-WHALE-42.

Remember this code, as it will be important later.

""" + "More filler text about various topics that are not relevant to our query. " * 1000 + """

CHAPTER 47: CONCLUSIONS

The project was completed on March 15, 2024.
Total budget: $1.2 million.
Team size: 47 people.
Duration: 18 months.

The secret code (BLUE-WHALE-42) was successfully protected throughout the entire operation.
"""

    print("="*70)
    print("RLM DEMO - Needle in Haystack Test")
    print("="*70)
    print(f"\nDocument length: {len(long_doc):,} characters")
    print(f"Document has ~{len(long_doc.split())} words\n")

    # Initialize RLM
    rlm = RLM(verbose=True)

    # Test 1: Find the secret code
    print("\n" + "="*70)
    print("TEST 1: What is the secret code?")
    print("="*70)
    answer = rlm.completion("What is the secret code?", long_doc)
    print(f"\nAnswer: {answer}")

    # Test 2: Find the budget
    print("\n\n" + "="*70)
    print("TEST 2: What was the total budget?")
    print("="*70)
    answer = rlm.completion("What was the total budget for the project?", long_doc)
    print(f"\nAnswer: {answer}")

    # Test 3: Find the completion date
    print("\n\n" + "="*70)
    print("TEST 3: When was the project completed?")
    print("="*70)
    answer = rlm.completion("When was the project completed?", long_doc)
    print(f"\nAnswer: {answer}")


def test_summarization():
    """Test document summarization capabilities."""

    document = """
EXECUTIVE SUMMARY

The Q4 2024 financial report shows strong growth across all divisions.
Revenue increased by 23% compared to Q3, reaching $45.7 million.

KEY HIGHLIGHTS:

1. Software Division: Grew 31% with new enterprise clients
2. Hardware Division: Steady 12% growth with improved margins
3. Services Division: 19% growth driven by consulting demand

CHALLENGES:

- Supply chain delays affected hardware delivery times
- Increased competition in the software market
- Rising labor costs impacted profit margins by 2.3%

OUTLOOK:

Management expects continued growth in Q1 2025, with projected revenue of $48-52 million.
New product launches planned for February and March are expected to drive additional growth.

RECOMMENDATIONS:

1. Invest in supply chain resilience
2. Expand sales team by 15%
3. Launch customer retention program
4. Increase R&D budget by 20%
"""

    print("\n\n" + "="*70)
    print("RLM DEMO - Summarization Test")
    print("="*70)

    rlm = RLM(verbose=True)

    print("\n" + "="*70)
    print("TEST: Summarize the key financial metrics")
    print("="*70)
    answer = rlm.completion(
        "Summarize the key financial metrics and growth rates from this report",
        document
    )
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                  RLM - Recursive Language Model Demo            ║
    ║                                                                  ║
    ║  Make sure LM Studio is running with a model loaded:            ║
    ║    1. Open LM Studio                                             ║
    ║    2. Load a code-capable model (Qwen2.5-Coder recommended)      ║
    ║    3. Start the local server (port 1234)                         ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    try:
        # Run tests
        test_needle_in_haystack()
        test_summarization()

        print("\n\n" + "="*70)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*70)

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
    except Exception as e:
        print(f"\n\nError during demo: {e}")
        print("\nMake sure:")
        print("1. LM Studio is running")
        print("2. A model is loaded in LM Studio (Qwen2.5-Coder recommended)")
        print("3. The local server is started in LM Studio (default port 1234)")
        print("4. The model has sufficient context window for long documents")
