from dataclasses import dataclass

@dataclass
class server_config:
    url_point: str = "localhost"
    port: int = 8000
    model_id = "gpt-4"
    deployed_model = "None"
    max_tokens = 4000
    temperature = 0.7
    logprobs=0

