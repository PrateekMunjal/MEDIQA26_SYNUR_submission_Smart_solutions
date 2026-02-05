import gradio as gr
from openai import OpenAI

TEMPERATURE=0.7
MAX_TOKENS=8000

client = OpenAI(
    base_url="http://worker-15:8000/v1",
    api_key="EMPTY"
)

SYSTEM_PROMPT = "You are a helpful assistant."

def chat(message, history):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print(history)

    for user, assistant in history:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})

    messages.append({"role": "user", "content": message})

    resp = client.chat.completions.create(
        model="Kimi-K2-Instruct", 
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

    return resp.choices[0].message.content

gr.ChatInterface(
    chat,
    title="Kimi-K2 (vLLM)",
    description="Local vLLM + FP8 + tool parser",
).launch(server_name="0.0.0.0", server_port=7860)