# Quick Setup Guide for RLM with LM Studio

## Step-by-Step Setup

### 1. Install LM Studio (5 minutes)

1. Go to [lmstudio.ai](https://lmstudio.ai/)
2. Download the installer for your OS (Windows/Mac/Linux)
3. Install and launch LM Studio

### 2. Download a Model (10-30 minutes depending on internet speed)

1. Open LM Studio
2. Click the search icon (🔍) on the left sidebar
3. Search for: **Qwen2.5-Coder**
4. Download one of these based on your RAM:

   **For 8GB RAM:**
   - `Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf` (~2GB download)

   **For 16GB RAM (Recommended):**
   - `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` (~4GB download)

   **For 32GB RAM:**
   - `Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf` (~8GB download)

### 3. Start LM Studio Server (30 seconds)

1. Click on "Local Server" (💻) in the left sidebar
2. At the top, select your downloaded model from the dropdown
3. Click **"Start Server"** button
4. You should see: `Server running on http://localhost:1234`

### 4. Install Python Dependencies (1 minute)

Open terminal/command prompt in the RLM project folder:

```bash
pip install -r requirements.txt
```

### 5. Test the Setup (2 minutes)

Run the demo to verify everything works:

```bash
python examples/demo.py
```

If you see the RLM processing iterations and generating answers, you're all set! 🎉

## Quick Usage

### Basic Query
```bash
python main.py "What is the Eternal Code?" -f examples/long_document.txt
```

### With Custom Settings
```bash
python main.py "Summarize the key findings" -f examples/long_document.txt --max-iter 15 -q
```

## Common Issues

### Issue: "Connection refused"
**Solution:** Make sure LM Studio server is running (green "Start Server" button should say "Stop Server")

### Issue: "Out of memory" or crashes
**Solution:**
- Use a smaller model (3B instead of 7B)
- In LM Studio, reduce "GPU Offload" slider
- Close other applications

### Issue: Model generates poor code
**Solution:**
- Make sure you're using a code-focused model (Qwen2.5-Coder, not base Qwen)
- Try increasing `--max-iter` to give the model more attempts
- Check that the model is properly loaded in LM Studio

### Issue: Very slow responses
**Solution:**
- In LM Studio, increase "GPU Offload" if you have a GPU
- Use a smaller model
- Make sure no other heavy applications are running

## Recommended LM Studio Settings

In the LM Studio server settings (Local Server tab):

- **Context Length**: 4096 or higher
- **GPU Offload**: Maximum (if you have GPU)
- **Temperature**: 0.7 (already set in RLM code)
- **Max Tokens**: 2048 (already set in RLM code)

## What Model Should I Use?

### Best for RLM:
1. **Qwen2.5-Coder** (Best overall - optimized for code)
2. **DeepSeek-Coder** (Good alternative)
3. **CodeLlama** (Also works well)

### Avoid:
- Base models (non-instruct versions)
- Models without code training
- Models smaller than 3B (too weak for complex reasoning)

## Next Steps

Once everything works:
1. Try your own documents with `-f your_document.txt`
2. Experiment with different `--max-iter` values
3. Try different models in LM Studio
4. Read the full [README.md](README.md) for advanced usage

---

Need help? Check the [Troubleshooting section in README.md](README.md#troubleshooting)
