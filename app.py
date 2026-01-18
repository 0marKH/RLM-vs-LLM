#!/usr/bin/env python3
"""
RLM Web UI - Beautiful Gradio interface for Recursive Language Models
"""

import gradio as gr
from pathlib import Path
from rlm.core import RLM
from rlm.llm_client import LMStudioClient
import time


def check_lm_studio_connection(base_url: str = "http://localhost:1234/v1") -> tuple[bool, str]:
    """
    Check if LM Studio is running and accessible.

    Returns:
        (is_connected, message)
    """
    try:
        client = LMStudioClient(base_url=base_url)
        # Try a simple generation to verify
        response = client.generate("Test", model="local-model", max_tokens=5)
        return True, "Connected to LM Studio"
    except Exception as e:
        return False, f"Cannot connect to LM Studio: {str(e)}"


def process_query_standard(
    query: str,
    context: str,
    base_url: str,
    max_context: int = 4000,
    progress=gr.Progress()
) -> tuple[str, str]:
    """
    Process query using standard LLM (no RLM, direct context).

    Returns:
        (answer, execution_log)
    """
    if not query or not context:
        return "Please provide both a query and context.", ""

    progress(0, desc="Processing with Standard LLM...")

    # Check connection
    is_connected, conn_msg = check_lm_studio_connection(base_url)
    if not is_connected:
        return f"Error: {conn_msg}\n\nPlease make sure LM Studio is running with a model loaded.", ""

    # Truncate context if too long
    truncated = False
    if len(context) > max_context:
        truncated_context = context[:max_context]
        truncated = True
    else:
        truncated_context = context

    # Build simple prompt
    prompt = f"""Document:
{truncated_context}

Question: {query}

Please answer the question based on the document above."""

    try:
        start_time = time.time()
        client = LMStudioClient(base_url=base_url)
        answer = client.generate(prompt, model="local-model", max_tokens=500)
        elapsed_time = time.time() - start_time

        warning = ""
        if truncated:
            warning = f"\n- ⚠️ **Warning**: Context truncated from {len(context):,} to {max_context:,} characters"

        execution_log = f"""
### Standard LLM Summary
- **Context Length**: {len(context):,} characters
- **Used**: {len(truncated_context):,} characters{warning}
- **Time Taken**: {elapsed_time:.2f} seconds
- **Status**: Completed successfully
"""

        progress(1.0, desc="Complete!")
        return answer, execution_log

    except Exception as e:
        return f"Error during processing: {str(e)}", f"Error: {str(e)}"


def process_query_rlm(
    query: str,
    context: str,
    max_iterations: int,
    verbose: bool,
    base_url: str,
    progress=gr.Progress()
) -> tuple[str, str]:
    """
    Process query using RLM approach.

    Returns:
        (answer, execution_log)
    """
    if not query or not context:
        return "Please provide both a query and context.", ""

    # Check connection
    is_connected, conn_msg = check_lm_studio_connection(base_url)
    if not is_connected:
        return f"Error: {conn_msg}\n\nPlease make sure LM Studio is running with a model loaded.", ""

    progress(0, desc="Initializing RLM...")

    # Initialize RLM
    rlm = RLM(
        root_model="local-model",
        sub_model="local-model",
        max_iterations=max_iterations,
        verbose=verbose,
        base_url=base_url
    )

    progress(0.2, desc="Processing query...")

    try:
        start_time = time.time()
        answer = rlm.completion(query, context)
        elapsed_time = time.time() - start_time

        execution_log = f"""
### RLM Summary
- **Context Length**: {len(context):,} characters
- **Max Iterations**: {max_iterations}
- **Time Taken**: {elapsed_time:.2f} seconds
- **Status**: Completed successfully
"""

        progress(1.0, desc="Complete!")
        return answer, execution_log

    except Exception as e:
        return f"Error during RLM processing: {str(e)}", f"Error: {str(e)}"


def compare_both(
    query: str,
    context: str,
    max_iterations: int,
    base_url: str,
    progress=gr.Progress()
) -> tuple[str, str]:
    """
    Compare RLM vs Standard LLM side by side.

    Returns:
        (combined_answer, execution_log)
    """
    if not query or not context:
        return "Please provide both a query and context.", ""

    # Check connection
    is_connected, conn_msg = check_lm_studio_connection(base_url)
    if not is_connected:
        return f"Error: {conn_msg}\n\nPlease make sure LM Studio is running with a model loaded.", ""

    progress(0, desc="Running Standard LLM...")

    # Run Standard LLM
    try:
        standard_answer, standard_log = process_query_standard(query, context, base_url)
    except Exception as e:
        standard_answer = f"Error: {str(e)}"
        standard_log = ""

    progress(0.5, desc="Running RLM...")

    # Run RLM
    try:
        rlm_answer, rlm_log = process_query_rlm(query, context, max_iterations, False, base_url)
    except Exception as e:
        rlm_answer = f"Error: {str(e)}"
        rlm_log = ""

    # Combine results
    combined_answer = f"""## 📄 Standard LLM Answer

{standard_answer}

---

## 🔄 RLM Answer

{rlm_answer}
"""

    combined_log = f"""
## Comparison

{standard_log}

{rlm_log}

**Note**: Standard LLM may miss information if document exceeds context window. RLM can process the full document.
"""

    progress(1.0, desc="Comparison complete!")
    return combined_answer, combined_log


def load_example_document() -> str:
    """Load the example long document."""
    example_path = Path(__file__).parent / "examples" / "long_document.txt"
    if example_path.exists():
        return example_path.read_text(encoding="utf-8")
    return "Example document not found. Please provide your own text."


# Custom CSS for clean styling
CUSTOM_CSS = """
@import url("https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Source+Serif+4:wght@400;600&display=swap");

:root {
    --bg-1: #0b0f14;
    --bg-2: #121822;
    --surface: #121a24;
    --ink: #e6edf3;
    --muted: #a5b0bb;
    --accent: #2dd4bf;
    --accent-2: #0ea5a3;
    --border: rgba(45, 212, 191, 0.18);
    --shadow: 0 22px 60px rgba(5, 10, 16, 0.55);
}

.gradio-container {
    background: radial-gradient(circle at top left, rgba(45, 212, 191, 0.14), transparent 55%),
        linear-gradient(145deg, var(--bg-1), var(--bg-2) 60%, #0a1118);
    font-family: "Space Grotesk", "Segoe UI", sans-serif;
    color: var(--ink);
    --body-text-color: var(--ink);
    --body-text-color-subdued: var(--muted);
    --body-background-fill: var(--bg-1);
    --block-background-fill: var(--surface);
    --block-title-text-color: var(--ink);
    --block-label-text-color: var(--ink);
    --block-info-text-color: var(--muted);
    --input-background-fill: #0f151f;
    --input-text-color: var(--ink);
    --input-placeholder-color: var(--muted);
    --button-secondary-text-color: var(--ink);
    --button-secondary-background-fill: #111a24;
    --button-secondary-border-color: rgba(15, 118, 110, 0.25);
    --button-secondary-hover-background-fill: #1a2532;
}

.gradio-container label,
.gradio-container .gr-label,
.gradio-container .gr-input-label,
.gradio-container .gr-markdown,
.gradio-container .gr-text,
.gradio-container .gr-accordion summary,
.gradio-container .gr-accordion .label,
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li {
    color: var(--ink) !important;
}

.gradio-container .gr-textbox textarea,
.gradio-container .gr-textbox input,
.gradio-container .gr-input,
.gradio-container .gr-form,
.gradio-container .gr-box {
    background: var(--input-background-fill);
    color: var(--ink);
    border-color: rgba(230, 237, 243, 0.12);
}

.gradio-container ::placeholder {
    color: var(--muted);
}

.gradio-container a {
    color: var(--accent);
}

.gradio-container .gr-button {
    color: var(--ink);
}

.app-shell {
    max-width: 1100px;
    margin: 0 auto;
    padding: 36px 24px 48px;
    gap: 24px;
}

.hero {
    background: var(--surface);
    border-radius: 20px;
    padding: 28px 32px;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    text-align: left;
}

.hero h1 {
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 2.25rem;
    margin-bottom: 8px;
    letter-spacing: -0.02em;
}

.hero p {
    margin: 0;
    color: var(--muted);
    font-size: 1.05rem;
}

.card {
    background: var(--surface);
    border-radius: 20px;
    padding: 22px;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
}

.actions-row {
    gap: 12px;
    align-items: center;
}

.actions-row .gr-button {
    border-radius: 999px !important;
    padding: 10px 18px !important;
    font-weight: 600;
}

.actions-row .primary {
    background: linear-gradient(120deg, var(--accent), var(--accent-2));
    color: #ffffff;
}

.gr-textbox textarea {
    font-family: "Space Grotesk", "Segoe UI", sans-serif;
    border-radius: 14px;
}

.gradio-container .gr-button,
.gradio-container .gr-textbox textarea,
.gradio-container .gr-textbox input,
.gradio-container .gr-accordion {
    transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
}

.gradio-container .gr-textbox textarea:focus,
.gradio-container .gr-textbox input:focus {
    border-color: rgba(45, 212, 191, 0.55);
    box-shadow: 0 0 0 2px rgba(45, 212, 191, 0.18);
}

.section-title {
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 6px;
}
"""


def create_ui():
    """Create and configure the Gradio interface."""

    with gr.Blocks(title="RLM - Recursive Language Model") as app:
        with gr.Column(elem_classes="app-shell"):
            gr.HTML("""
                <div class="hero">
                    <h1>RLM Document Explorer</h1>
                    <p>Ask questions about long documents using your local LM Studio model.</p>
                </div>
            """)

            with gr.Group(elem_classes="card"):
                query_input = gr.Textbox(
                    label="Question",
                    placeholder="What is the main topic of this document?",
                    lines=2
                )

                with gr.Tabs():
                    with gr.TabItem("Paste Text"):
                        context_input = gr.Textbox(
                            label="Document",
                            placeholder="Paste your document here...",
                            lines=10
                        )
                    with gr.TabItem("Upload File"):
                        file_input = gr.File(
                            label="Upload Document",
                            file_types=[".txt", ".md", ".pdf"]
                        )

                with gr.Row(elem_classes="actions-row"):
                    rlm_btn = gr.Button("🔄 Process with RLM", variant="primary", size="lg")
                    standard_btn = gr.Button("📄 Standard LLM", variant="secondary", size="lg")
                    compare_btn = gr.Button("⚖️ Compare Both", variant="secondary", size="lg")

                with gr.Row():
                    load_example_btn = gr.Button("📝 Load example", size="sm")
                    clear_btn = gr.Button("🗑️ Clear", size="sm")

                with gr.Accordion("Advanced settings", open=False):
                    max_iter_slider = gr.Slider(
                        minimum=1,
                        maximum=30,
                        value=10,
                        step=1,
                        label="Max iterations"
                    )

                    base_url_input = gr.Textbox(
                        label="LM Studio API URL",
                        value="http://localhost:1234/v1"
                    )

            with gr.Group(elem_classes="card"):
                gr.Markdown("**Results**", elem_classes="section-title")
                answer_output = gr.Textbox(
                    label="Answer",
                    lines=8,
                    interactive=False
                )

                with gr.Accordion("Run details", open=False):
                    log_output = gr.Markdown()

            with gr.Accordion("Example questions", open=False):
                gr.Examples(
                    examples=[
                        ["What is the Eternal Code mentioned in the document?"],
                        ["Who was the lead researcher on the expedition?"],
                        ["What was the total budget for the project?"],
                        ["Summarize the key findings in 3 bullet points"],
                    ],
                    inputs=[query_input],
                    label=None
                )

            with gr.Accordion("About RLM", open=False):
                gr.Markdown("""
                **RLM** lets LLMs explore documents beyond their context window by executing code on the text.

                **Requirements**: LM Studio running with a code-capable model (Qwen2.5-Coder recommended)

                [Original Paper](https://arxiv.org/abs/2512.24601) | [GitHub](https://github.com/alexzhang13/rlm)
                """)

        # Handle file upload
        def handle_file_upload(file):
            if file is None:
                return ""
            try:
                content = file.read()
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
                return content
            except Exception as e:
                return f"Error reading file: {str(e)}"

        file_input.change(
            fn=handle_file_upload,
            inputs=[file_input],
            outputs=[context_input]
        )

        load_example_btn.click(
            fn=load_example_document,
            outputs=context_input
        )

        clear_btn.click(
            fn=lambda: ("", "", None),
            outputs=[query_input, context_input, file_input]
        )

        # RLM button
        rlm_btn.click(
            fn=lambda q, c, m, u: process_query_rlm(q, c, m, False, u),
            inputs=[query_input, context_input, max_iter_slider, base_url_input],
            outputs=[answer_output, log_output]
        )

        # Standard LLM button
        standard_btn.click(
            fn=lambda q, c, u: process_query_standard(q, c, u),
            inputs=[query_input, context_input, base_url_input],
            outputs=[answer_output, log_output]
        )

        # Compare button
        compare_btn.click(
            fn=lambda q, c, m, u: compare_both(q, c, m, u),
            inputs=[query_input, context_input, max_iter_slider, base_url_input],
            outputs=[answer_output, log_output]
        )

    return app


def main():
    """Launch the Gradio app."""
    print("""
    ================================================================
                        RLM Web UI Starting...

      Make sure LM Studio is running with a model loaded!
      Then open the URL shown below in your browser.
    ================================================================
    """)

    app = create_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS
    )


if __name__ == "__main__":
    main()
