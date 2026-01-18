#!/usr/bin/env python3
"""
CLI interface for RLM.
Run long-context queries against documents using local LLMs.
"""

import argparse
from pathlib import Path
from rlm.core import RLM


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight RLM - Process long documents with local LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "What is the main topic?" -f document.txt
  python main.py "Summarize chapter 5" -f book.txt --max-iter 15
  python main.py "Find the secret code" -c "Your context here..."

  Note: Make sure LM Studio is running with a model loaded before running queries.
        """
    )

    parser.add_argument("query", help="Your question about the document")
    parser.add_argument("-f", "--file", help="Path to document file")
    parser.add_argument("-c", "--context", help="Direct context string")
    parser.add_argument("--model", default="local-model", help="Root model (default: local-model)")
    parser.add_argument("--sub-model", default="local-model", help="Sub-query model (default: local-model)")
    parser.add_argument("--base-url", default="http://localhost:1234/v1", help="LM Studio API URL (default: http://localhost:1234/v1)")
    parser.add_argument("--max-iter", type=int, default=10, help="Max iterations (default: 10)")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress verbose output")

    args = parser.parse_args()

    # Load context
    if args.file:
        try:
            context = Path(args.file).read_text(encoding='utf-8')
        except FileNotFoundError:
            print(f"Error: File '{args.file}' not found")
            return 1
        except Exception as e:
            print(f"Error reading file: {e}")
            return 1
    elif args.context:
        context = args.context
    else:
        print("Error: Provide context via --file or --context")
        parser.print_help()
        return 1

    print(f"Loaded {len(context):,} characters")
    print(f"Using {args.model} (sub: {args.sub_model})")
    print(f"Query: {args.query}\n")

    # Initialize and run RLM
    rlm = RLM(
        root_model=args.model,
        sub_model=args.sub_model,
        max_iterations=args.max_iter,
        verbose=not args.quiet,
        base_url=args.base_url
    )

    try:
        answer = rlm.completion(args.query, context)

        print("\n" + "="*50)
        print("FINAL ANSWER:")
        print("="*50)
        print(answer)
        return 0

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 130
    except Exception as e:
        print(f"\nError: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
