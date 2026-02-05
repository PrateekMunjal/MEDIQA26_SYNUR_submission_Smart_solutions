# SYNUR
>>> ds = load_dataset("json", data_files={"train": url})
>>> url
'https://huggingface.co/datasets/microsoft/SYNUR/resolve/main/data/synur_dataset.jsonl'

# SIMORD
>>> url2 = "https://huggingface.co/datasets/microsoft/SIMORD/resolve/main/data"
>>> ds2 = load_dataset("json", data_files={"train": f"{url2}/train.json", "valid": f"{url2}/dev.json", "test": f"{url2}/test.json"})