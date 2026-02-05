import os
from benchmark_registry import register_benchmark
from benchmarks.base import BaseBenchmark
import multiprocessing as mp
from datasets import load_dataset
import json
from json_repair import repair_json
from tqdm import tqdm
from benchmarks.mediqa import prompts
import ast

@register_benchmark("mediqa_synur_stage2_5")
class MEDIQA_SYNUR_STAGE2_5(BaseBenchmark):
    def __init__(self, dataset_config, server_config, io_config, prompt_config, retries=5, delay=2, **kwargs):
        super().__init__(dataset_config, server_config, io_config, prompt_config, retries, delay, **kwargs)

        self.n_cpu_cores = int(0.9 * mp.cpu_count())
        self.results_dir = os.path.join(self.results_dir, self.server_config.deployed_model, self.prompt_config.type)
        os.makedirs(self.results_dir, exist_ok=True)

        # # Used to extract predictions after post processing outputs
        self.PREDICTION_KEY = 'predicted_answer'

    def build_conversation(self, example, idx):
        # system_prompt = prompts.system_prompt_stage_2_5
        system_prompt = prompts.system_prompt_stage_2_5_score

        observations = example["predicted_responses"]
        candidate_fields = example["candidate_keys_metadata"]

        user_prompt = f"""
        CLINICAL TRANSCRIPT:
        {example['transcript']}

        EXTRACTED OBSERVATIONS:
        {json.dumps(observations, indent=2)}

        CANDIDATE EHR FIELDS:
        {json.dumps(candidate_fields, indent=2)}
        """

        if self.server_config.deployed_model == "gpt-oss-120b":
            system_prompt = f"{system_prompt}\nReasoning: high"

        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        if "id" not in example:
            example["id"] = idx

        example["input"] = conversation
        return example


    def load_data(self):

        dataset_split = self.dataset_config.split
        # self.dataset_config.path = os.path.join(self.dataset_config.path, f'{dataset_split}.jsonl')
        if self.io_config.verbose_mode:
            print(f"Loading {os.path.basename(self.dataset_config.path)} from path: {self.dataset_config.path}")

        ds = load_dataset("json", data_files={dataset_split: self.dataset_config.path})
        ds = ds[dataset_split]

        if self.io_config.sanity_check:
            ds = ds.select(range(min(30, len(ds))))

        ds = ds.map(self.build_conversation, with_indices=True, num_proc=self.n_cpu_cores, load_from_cache_file=False)
        return ds
    
    def get_references(self, data):
        return {}

    def evaluate(self, predictions, references):
        return {}

    # def post_process(self, example):
    #     try:
    #         cand_keys_mdata = example['candidate_keys_metadata']
    #         new_metadata = []   
    #         new_cand_keys = ast.literal_eval(example['llm_response']['message_content'])
    #         new_cand_keys = [int(x) for x in new_cand_keys]
    #         example['candidate_keys'] = new_cand_keys
    #         for tempkey in cand_keys_mdata:
    #             if int(tempkey['id']) in new_cand_keys:
    #                 new_metadata.append(tempkey)
            
    #         example['candidate_keys_metadata'] = new_metadata
    #     except Exception as e:
    #         print(e)
    #         return example
        
    #     return example

    def post_process(self, example):
        threshold = 2
        try:
            cand_keys_mdata = example['candidate_keys_metadata']
            new_metadata = []   
            new_cand_list = ast.literal_eval(repair_json(example['llm_response']['message_content']))
            new_cand_scores = {}
            for temp in new_cand_list:
                new_cand_scores[temp['field_id']] = int(temp['score'])
            new_cand_keys = []
            for k,v in new_cand_scores.items():
                if v >= threshold:
                    new_cand_keys.append(int(k))
            # new_cand_keys = [int(x) for x in new_cand_keys]
            example['candidate_keys'] = new_cand_keys
            for tempkey in cand_keys_mdata:
                if int(tempkey['id']) in new_cand_keys:
                    new_metadata.append(tempkey)
                elif tempkey['id'] in example['candidate_scores']:
                    if example['candidate_scores'][tempkey['id']] and float(example['candidate_scores'][tempkey['id']]) > 0:
                        new_metadata.append(tempkey)
        
            example['candidate_keys_metadata'] = new_metadata
        except Exception as e:
            print(e)
            return example
        
        return example