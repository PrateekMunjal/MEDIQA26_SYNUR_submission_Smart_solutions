import requests
from configs import server_config
from openai import OpenAI

def is_server_running(config: server_config, debug=False):
    url = f"http://{config.url_point}:{config.port}/v1/models"
    if debug:
        print(f"Hitting URL: {url}")

    try:
        response = requests.get(url)
        if response.status_code == 200:
            if debug: print("Server is running.")
            return True
    except requests.ConnectionError:
        raise ConnectionRefusedError
    return False

def get_client(config: server_config):
    client = OpenAI(api_key="EMPTY", base_url=f"http://{config.url_point}:{config.port}/v1")
    return client, config.model_id