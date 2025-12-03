🔥 INFY_ZERO Architecture
3-Agent Pipeline:

RequestOrchestrator (Agent 1)

Routes requests
Load balancing
Queue management
Metrics tracking


InferenceExecutor (Agent 2)

Multi-backend execution (vLLM, Ollama, Custom)
Unified API across backends
Error handling


PipelineOptimizer (Agent 3)

Response caching
Batch processing
Performance monitoring
Auto-scaling signals



Key Features:
✅ Single API for multiple backends
✅ Async/await for concurrency
✅ Built-in caching
✅ Performance analytics
✅ Batch inference
✅ Request tracing



Setup :
# Start vLLM
python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-2-7b-hf

# Start Ollama
ollama serve

# Run INFY_ZERO
python infy_zero_main.py
