import os
from benchmark_registry import register_benchmark
from benchmarks.base import BaseBenchmark
import multiprocessing as mp
from datasets import load_dataset
import json
from json_repair import repair_json
from tqdm import tqdm
from benchmarks.mediqa import prompts

@register_benchmark("mediqa_synur_stage3_transcript")
class MEDIQA_SYNUR_STAGE3(BaseBenchmark):
    def __init__(self, dataset_config, server_config, io_config, prompt_config, retries=5, delay=2, **kwargs):
        super().__init__(dataset_config, server_config, io_config, prompt_config, retries, delay, **kwargs)

        self.n_cpu_cores = int(0.9 * mp.cpu_count())
        self.results_dir = os.path.join(self.results_dir, self.server_config.deployed_model, self.prompt_config.type)
        os.makedirs(self.results_dir, exist_ok=True)

        # # Used to extract predictions after post processing outputs
        self.PREDICTION_KEY = 'predicted_answer'

    def build_conversation(self, example, idx):
        system_prompt = prompts.prompt_stage3_transcript

        observations = example["predicted_responses"]
        candidate_fields = example["candidate_keys_metadata"]


        user_prompt = f"""
        You are filling structured EHR fields from transcript.

        TRANSCRIPT:
        {example['transcript'].replace("[Clinician] ", "")}

        CANDIDATE_FIELDS:
        {json.dumps(candidate_fields, indent=2)}

        INSTRUCTIONS:
        - For each candidate field:
        - Assign a value ONLY if supported by observations.
        - SINGLE_SELECT / MULTI_SELECT: choose ONLY from value_enum.
        - STRING: extract a short phrase from evidence.
        - If no evidence exists, OMIT the field.
        - Do NOT invent new fields or values.
        - Output JSON array:
        {{ "id": <field_id>, "value": <value or list> }}

        Let's think step-by-step.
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
        return {ex['id']: ex['ground_truth'] for ex in data}

    def evaluate(self, predictions, references):
        correct = 0
        assert len(predictions) == len(references)
        for id_, pred in tqdm(predictions.items()):
            assert id_ in references
            ref = references[id_]
            if pred == ref:
                correct += 1

        acc = correct / len(predictions)
        return {'Accuracy':100. * acc}