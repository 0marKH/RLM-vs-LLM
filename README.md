# RLM - Recursive Language Model

A lightweight implementation of Recursive Language Models (RLM) for processing documents that exceed your local LLM's context window. RLM allows models to explore long texts through code execution, enabling analysis of documents with hundreds of thousands or millions of tokens.

## What is RLM?

RLM gives language models the ability to write and execute Python code to explore large documents. Instead of trying to fit the entire document into the context window, the model:

1. Analyzes the query
2. Writes code to search, filter, and extract relevant information
3. Can spawn sub-LLM calls on specific chunks
4. Combines findings into a final answer

This approach allows processing of arbitrarily long documents using models that run on consumer hardware.

## Features

- **Local & Private**: Runs entirely on your machine using LM Studio
- **User-Friendly**: Visual model management with LM Studio's GUI
- **Lightweight**: Works on laptops with 8-16GB RAM
- **No GPU Required**: CPU-only operation (GPU accelerates but isn't mandatory)
- **Safe Sandbox**: Code execution in a restricted environment
- **Recursive Calls**: Sub-LLM queries for parallel chunk processing
- **Flexible Models**: Supports any GGUF model in LM Studio

## Architecture

```
┌─────────────────────────────────────────────────┐
│              YOUR QUERY                         │
└─────────────────┬───────────────────────────────┘
                  ▼
┌─────────────────────────────────────────────────┐
│         ROOT LLM (Orchestrator)                 │
│  - Sees query + context metadata                │
│  - Writes Python code to explore                │
│  - Can spawn sub-LLM calls                      │
└─────────────────┬───────────────────────────────┘
                  ▼
┌─────────────────────────────────────────────────┐
│         PYTHON REPL SANDBOX                     │
│  - `context` variable holds document            │
│  - Safe code execution (no file/network I/O)    │
│  - Call sub_llm(chunk, question)                │
└─────────────────────────────────────────────────┘
```

## Prerequisites

### 1. Install LM Studio

Download and install LM Studio from [lmstudio.ai](https://lmstudio.ai/)

**Supports:** Windows, macOS, Linux

### 2. Download a Model in LM Studio

Open LM Studio and download a code-capable model. Recommended models:

**Best for RLM (Code-focused):**
- `Qwen2.5-Coder-7B-Instruct` (Recommended for 16GB RAM)
- `Qwen2.5-Coder-3B-Instruct` (Good for 8GB RAM)
- `DeepSeek-Coder-6.7B-Instruct`
- `CodeLlama-7B-Instruct`

**General Purpose (also work well):**
- `Llama-3.1-8B-Instruct`
- `Mistral-7B-Instruct`
- `Phi-3-Medium`

**Quantization Guide:**
- **8GB RAM**: Use Q4_K_M quantization
- **16GB RAM**: Use Q4_K_M or Q5_K_M quantization
- **32GB RAM**: Use Q5_K_M or Q6_K quantization

### 3. Start LM Studio Server

1. Open LM Studio
2. Click on "Local Server" tab (left sidebar)
3. Load your chosen model
4. Click "Start Server"
5. Verify it's running on `http://localhost:1234`

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Web UI (Recommended for Beginners)

The easiest way to use RLM is through the beautiful Gradio web interface:

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the web UI
python app.py
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

**Features:**
- 🎨 Beautiful, intuitive interface
- 📊 Real-time connection status
- 📝 Example queries and documents
- ⚙️ Adjustable settings (iterations, verbosity)
- 📋 Copy answers with one click

### Command Line Usage

For power users and scripting:

```bash
# Query a document (uses currently loaded model in LM Studio)
python main.py "What is the main topic?" -f examples/long_document.txt

# More iterations for complex queries
python main.py "Find all mentions of the budget" -f report.txt --max-iter 15

# Quiet mode (less verbose output)
python main.py "What is the secret code?" -f document.txt -q

# Use different LM Studio server URL
python main.py "Summarize this" -f doc.txt --base-url http://localhost:5000/v1
```

### Running Examples

**Basic Demo:**
```bash
python examples/demo.py
```

The demo tests:
- Needle in haystack: Finding specific information in long documents
- Multiple queries: Budget, dates, and codes
- Summarization: Extracting key points from reports

**Comparison Demo (RLM vs Standard LLM):**
```bash
python examples/compare.py
```

This demonstrates the difference between:
- Standard LLM: Limited by context window
- RLM: Can process arbitrarily long documents

### Programmatic Usage

```python
from rlm.core import RLM

# Initialize RLM
rlm = RLM(
    root_model="local-model",  # Uses currently loaded LM Studio model
    sub_model="local-model",    # Can use same or different model
    max_iterations=10,
    verbose=True
)

# Load your document
with open("long_document.txt") as f:
    context = f.read()

# Query it
answer = rlm.completion("What is the secret code?", context)
print(answer)
```

## Project Structure

```
RLM/
├── rlm/
│   ├── __init__.py      # Package exports
│   ├── core.py          # Main RLM orchestration logic
│   ├── sandbox.py       # Safe code execution environment
│   ├── llm_client.py    # LM Studio API wrapper
│   └── prompts.py       # System prompts for RLM
├── examples/
│   ├── demo.py          # Demonstration script
│   └── long_document.txt # Sample document
├── main.py              # CLI interface
├── requirements.txt     # Python dependencies
├── config.yaml          # Configuration options
└── README.md            # This file
```

## How It Works

### 1. Context Loading
The document is loaded and made available to the sandbox as the `context` variable.

### 2. Iterative Exploration
The root LLM receives:
- Your query
- Context metadata (length, etc.)
- Conversation history from previous iterations

### 3. Code Generation
The model writes Python code to explore the document:

```python
# Example: Search for keywords
import re
matches = re.findall(r'.{50}secret code.{50}', context, re.IGNORECASE)
print(matches[:5])
```

### 4. Code Execution
Code runs in a safe sandbox with:
- Limited builtins (no file I/O, network, imports)
- Access to `context`, `context_length`, `results` variables
- Ability to call `sub_llm(chunk, question)` for parallel processing

### 5. Sub-LLM Calls
For large documents, the model can process chunks in parallel:

```python
# Split document
chunks = [context[i:i+2000] for i in range(0, len(context), 2000)]

# Process each chunk
for i, chunk in enumerate(chunks[:10]):
    answer = sub_llm(chunk, "Does this mention the budget?")
    results[f"chunk_{i}"] = answer
```

### 6. Answer Synthesis
Results are fed back to the model, which continues exploring or provides the final answer.

## Configuration

Edit [config.yaml](config.yaml) to customize:

```yaml
lm_studio:
  base_url: "http://localhost:1234/v1"

models:
  root: "local-model"
  sub: "local-model"

execution:
  max_iterations: 10
  verbose: true
  max_tokens_root: 2048
  max_tokens_sub: 500
  temperature: 0.7
```

## LM Studio Tips

### GPU Configuration
In LM Studio, you can control GPU offloading:
1. Go to model settings
2. Adjust "GPU Offload" slider
3. Higher = more GPU layers = faster (but uses more VRAM)
4. Lower = more CPU layers = slower (but uses less VRAM)

### Context Window
- Ensure your model has sufficient context window
- Recommended: At least 4K context window
- Larger is better for RLM operations

### Performance Settings
- **Temperature**: 0.7 is good for balanced output
- Lower (0.1-0.3) for more deterministic code generation
- Higher (0.8-1.0) for more creative responses

### Multiple Models
If you want to use different models for root and sub-queries:
1. You'll need to manually specify model names in the code
2. LM Studio typically uses "local-model" for the loaded model
3. Check LM Studio's API documentation for multi-model support

## Troubleshooting

| Problem | Solution |
|---------|----------|
| **Connection refused** | Make sure LM Studio server is running (port 1234) |
| **Model not loaded** | Load a model in LM Studio and start the server |
| **Out of memory** | Use smaller model or reduce GPU offload in LM Studio |
| **Slow responses** | Increase GPU offload or use smaller quantization |
| **Code execution errors** | Check sandbox.py for restricted operations |
| **Max iterations reached** | Increase `--max-iter` or simplify query |
| **Poor code quality** | Use code-focused models like Qwen2.5-Coder |

## Performance Tips

1. **Choose code-capable models**: Models trained on code (Qwen2.5-Coder, DeepSeek-Coder) work best
2. **Adjust max iterations**: Complex queries may need more iterations
3. **GPU acceleration**: Maximize GPU offload in LM Studio for speed
4. **Pre-filter documents**: Remove irrelevant sections before querying
5. **Monitor in LM Studio**: Watch token usage and performance in real-time

## Safety & Limitations

### Sandbox Restrictions
The code execution sandbox prevents:
- File system access (open, read, write)
- Network operations (requests, urllib)
- Process spawning (os.system, subprocess)
- Dynamic imports (only `re` module allowed)

### Current Limitations
- Cannot access external information (only the provided context)
- Limited by the root model's coding ability
- May require multiple iterations for complex queries
- No persistent memory across sessions
- Single model mode (same model for root and sub-queries recommended)

## Examples

### Find Specific Information
```bash
python main.py "What is the Eternal Code?" -f examples/long_document.txt
```

### Summarize Sections
```bash
python main.py "Summarize the key findings from the expedition" -f examples/long_document.txt
```

### Extract Data
```bash
python main.py "List all the dates mentioned in the document" -f examples/long_document.txt
```

### Multi-step Analysis
```bash
python main.py "Who was the lead researcher and what was the total budget?" -f examples/long_document.txt
```

## Why LM Studio?

### Advantages over Ollama:
1. **Visual Interface**: See what's happening in real-time
2. **Easy Model Management**: Download and switch models with clicks
3. **Better Hardware Control**: Visual GPU/CPU allocation
4. **Performance Monitoring**: Real-time token/s and memory usage
5. **Windows Support**: Better integration on Windows
6. **OpenAI API**: Compatible with more tools and libraries

## Future Enhancements

- [ ] Caching of sub-LLM results
- [ ] Streaming output for real-time progress
- [ ] Web UI with Gradio
- [ ] Sentence-aware chunking
- [ ] Parallel sub-LLM calls (async)
- [ ] Multi-level recursion (sub-sub-LLMs)
- [ ] Additional tools (web search, file browsing)
- [ ] Session memory for follow-up queries
- [ ] Support for multiple loaded models in LM Studio

## Resources

- [Original RLM Paper (arXiv:2512.24601)](https://arxiv.org/abs/2512.24601)
- [Alex Zhang's Blog Post](https://alexzhang13.github.io/blog/2025/rlm/)
- [Official RLM Repository](https://github.com/alexzhang13/rlm)
- [LM Studio Documentation](https://lmstudio.ai/docs)
- [LM Studio Download](https://lmstudio.ai/)

## Contributing

This is an experimental implementation. Contributions are welcome!

## License

MIT License - See LICENSE file for details

## Citation

If you use this implementation in research, please cite the original RLM paper:

```bibtex
@article{zhang2024rlm,
  title={Recursive Language Models},
  author={Zhang, Alex and others},
  journal={arXiv preprint arXiv:2512.24601},
  year={2024}
}
```

## Acknowledgments

- Based on the RLM concept by Alex Zhang
- Built for local LLM inference with LM Studio
- Inspired by the need for long-context processing on consumer hardware

---

**Happy Exploring!** 🚀
