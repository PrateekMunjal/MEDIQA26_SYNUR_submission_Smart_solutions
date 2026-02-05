export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-12.2/lib64:/usr/local/cuda-12.9/lib64

python -m vllm.entrypoints.openai.api_server \
    --model moonshotai/Kimi-K2-Instruct \
    --port 8000 \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.98 \
    --trust-remote-code \
    --enable_prefix_caching \
    --max-model-len 64000 \
    --max-num-seqs 128 \
    --tool-call-parser kimi_k2 \
    --quantization fp8 \
    --max_logprobs 20 \
    --served-model-name Kimi-K2-Instruct


# python -m vllm.entrypoints.openai.api_server \
#     --model deepseek-ai/DeepSeek-V3.1 \
#     --port 8000 \
#     --tensor-parallel-size 8 \
#     --gpu-memory-utilization 0.85 \
#     --trust-remote-code \
#     --enable_prefix_caching \
#     --reasoning-parser qwen3 \
#     --served-model-name DeepSeek-V3.1

# python -m vllm.entrypoints.openai.api_server \
#     --model /models_llm/MEDIC_v2_models/moonshotai_Kimi-K2-Thinking \
#     --trust-remote-code --tensor-parallel-size 8 \
#     --enable-auto-tool-choice --tool-call-parser kimi_k2 \
#     --enforce-eager --gpu-memory-utilization 0.98 \
#     --max-model-len 64000 --served-model-name moonshotai_Kimi-K2-Thinking


# python -m vllm.entrypoints.openai.api_server \
#     --model openai/gpt-oss-120b \
#     --port 8000 \
#     --tensor-parallel-size 8 \
#     --gpu-memory-utilization 0.85 \
#     --trust-remote-code \
#     --enable_prefix_caching \
#     --reasoning_parser GptOss \
#     --served-model-name gpt-oss-120b