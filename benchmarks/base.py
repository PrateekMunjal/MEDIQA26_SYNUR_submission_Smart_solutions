from abc import ABC, abstractmethod
from server_utils import get_client
import time
from datasets import load_dataset
import os
import multiprocessing as mp
import json
from transformers import AutoTokenizer
from tqdm import tqdm
from datasets import Value, Features
import sys, math

class BaseBenchmark(ABC):
    def __init__(self, dataset_config, server_config, io_config, prompt_config, retries=5, delay=2, **kwargs):
        super().__init__()
        self.dataset_config = dataset_config
        self.server_config  = server_config
        self.io_config = io_config
        self.prompt_config = prompt_config
        self.results_dir = io_config.output_path
        self.retries = retries
        self.delay = delay
        self.n_proc = int(0.9 * mp.cpu_count())
        self.llm_tokenizer = None
        self.PREDICTION_KEY = 'llm_response'

    def load_data(self):
        pass

    def post_process(self, example):
        return example

    def save_post_process_results(self, hf_data):
        post_pred_path = os.path.join(self.results_dir, 'post_processed_outputs.json')
        hf_data.to_json(post_pred_path, lines=True)

        ##
        # df = hf_data.to_pandas()
        # df.to_json(os.path.join(self.results_dir, 'post_processed_outputs.jsonl'), orient="records", lines=True)


    def get_references(self, data):
        pass

    def evaluate(self, predictions, references):
        correct = 0
        assert len(predictions) == len(references)
        for id_, pred in tqdm(predictions.items()):
            assert id_ in references
            if pred==references[id_]:
                correct += 1
        acc = correct / len(predictions)
        return {'Accuracy':100. * acc}

    def generate_single_response(self, datapoint, return_only_reponse=False):
        client, _ = get_client(self.server_config)
        deployed_model_name = self.server_config.deployed_model
        request_access = False
        llm_response_content = None
        llm_reasoning_content = None
        for attempt in range(self.retries):
            try:
                llm_response = client.chat.completions.create(
                    model=deployed_model_name,
                    temperature=0.05,
                    max_tokens=self.server_config.max_tokens,
                    messages=datapoint['input']
                )
                llm_response = llm_response.choices[0].message
                llm_response_content = llm_response.content
                try:
                    llm_reasoning_content = llm_response.reasoning_content
                    if not llm_response_content:
                        llm_response_content = llm_reasoning_content
                except Exception as e:
                    llm_reasoning_content = f"Exception occured: {e}"
                request_access = True
                break

            except Exception as e:
                print(f"Retry {attempt}/{self.retries}: {e}")
                time.sleep(self.delay)
        
        if not request_access:
            llm_reasoning_content = "FAILED"
        
        final_llm_response = {"message_content": llm_response_content, "reasoning_content": llm_reasoning_content}
        
        if return_only_reponse:
            return final_llm_response
        datapoint['llm_response'] = final_llm_response
        return datapoint

    def run(self):
        hf_input = self.load_data()
        n_datapoints = len(hf_input)

        if self.io_config.sanity_check:
            self.results_dir = f"{self.results_dir.rstrip('/')}_sanity"

        os.makedirs(self.results_dir, exist_ok=True)

        pred_fpath = os.path.join(self.results_dir, 'raw_llm_outputs.json')
        if os.path.exists(pred_fpath):
            hf_input = load_dataset("json", data_files=pred_fpath, split='train')
        else:
            hf_input = hf_input.map(self.generate_single_response, num_proc=self.n_proc, desc=f"Generating responses (total:{n_datapoints})...", load_from_cache_file=False)
            hf_input.to_json(pred_fpath, lines=True)

        if self.io_config.only_raw_preds:
            return {}
        
        hf_input = hf_input.map(self.post_process, num_proc=self.n_proc, load_from_cache_file=False, desc="Post processing responses...")
        self.save_post_process_results(hf_input)

        preds = {ex['id']: ex[self.PREDICTION_KEY] for ex in hf_input if self.PREDICTION_KEY in ex}
        refs = self.get_references(hf_input)

        metrics = self.evaluate(predictions=preds, references=refs)
        
        if metrics:
            with open(os.path.join(self.results_dir, "metrics.json"), "w") as fp:
                json.dump(metrics, fp, indent=4)

        return metrics