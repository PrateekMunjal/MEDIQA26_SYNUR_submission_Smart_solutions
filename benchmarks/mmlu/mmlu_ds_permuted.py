from benchmarks.base import BaseBenchmark
from benchmark_registry import register_benchmark
import os
import multiprocessing as mp
from datasets import load_dataset, concatenate_datasets
import re
from json_repair import repair_json
import json
from tqdm import tqdm
import string
import itertools, copy

@register_benchmark("mmlu_permuted_bench")
class MMLU_ProBench(BaseBenchmark):

    def __init__(self, dataset_config, server_config, io_config, prompt_config, **kwargs):
        super().__init__(dataset_config, server_config, io_config, prompt_config, **kwargs)

        self.n_cpu_cores = int(0.9 * mp.cpu_count())
        self.results_dir = os.path.join(self.results_dir, self.server_config.deployed_model, self.prompt_config.type)
        os.makedirs(self.results_dir, exist_ok=True)

        # # Used to extract predictions after post processing outputs
        self.PREDICTION_KEY = 'predicted_answer'
        self.choice_to_int = [ord(c)-65 for c in string.ascii_uppercase]

        self.LETTER_MAP = [c for c in string.ascii_uppercase]

    def build_conversation(self, example, idx):
        system_prompt = """
        You are a knowledge expert, you are supposed to answer the multi-choice question. 
        Please think step-by-step to solve the question and then provide the final choice. 
        Your output should only contain a JSON dict formatted as {"step_by_step_thinking": str(your_step_by_step_thinking_procress_to_solve_the_question), "answer": str(only_final_choice)}.'
        """
        
        choice_labels = [c for c in string.ascii_uppercase]

        question_text = example['question']
        option_choices = example['choices']
        if len(option_choices) > len(choice_labels):
            raise NotImplementedError

        choice_labels = choice_labels[:len(option_choices)]
        choice_lists = [f"({choice_label}) {choice}" for choice_label, choice in zip(choice_labels, option_choices)]
        choice_text = "\n".join(choice_lists)
        bench_type = self.prompt_config.type
        qa_template = "Question: {question}\n{choice_text}\nAnswer:"

        if bench_type.startswith("few-shot-cot"):
            raise NotImplementedError
        else:
            user_prompt = qa_template.format(question=question_text, choice_text=choice_text)

        if self.server_config.deployed_model == "gpt-oss-120b":
            system_prompt = f"{system_prompt}\n Reasoning: high"
        
        conversation = [
            {"role":"system", "content": system_prompt},
            {"role": "user",  "content": user_prompt}
        ]

        if 'id' not in example:
            example['id'] = idx

        example['input'] = conversation
        return example


    # def permute_choices(self, example, idx):

    #     choices = example['choices']
    #     gold    = example['answer']

    #     out = {k: [] for k in example.keys()}
    #     out["perm_id"] = []
    #     out["orig_idx"] = []

    #     for perm in itertools.permutations(range(4)):
            
    #         new_choices = [choices[i] for i in perm]

    #         inv = [0]*4
    #         for new_pos, old_pos in enumerate(perm):
    #             inv[old_pos] = new_pos

    #         new_gold = inv[gold]

    #         for k in example.keys():
    #             if k not in ("choices", "answer"):
    #                 out[k].append(copy.deepcopy(example[k]))

    #             # out[k].append(example[k])
            
    #         out['choices'].append(new_choices)
    #         out['answer'].append(new_gold)

    #         out["perm_id"].append("_".join(map(str, perm)))
    #         out["orig_idx"].append(idx)
        
    #     return out

    def permute_choices_batch(self, batch, indices):

        out = {k: [] for k in batch.keys()}
        out["perm_id"] = []
        # out["orig_idx"] = []

        bs = len(batch["choices"])
        for j in range(bs):
            choices = batch["choices"][j]
            gold    = batch["answer"][j]
            if len(choices) != 4:
                continue

            for perm in itertools.permutations(range(4)):
                new_choices = [choices[i] for i in perm]

                inv = [0]*4
                for new_pos, old_pos in enumerate(perm):
                    inv[old_pos] = new_pos
                new_gold = inv[gold]

                for k in batch.keys():
                    if k in ("choices", "answer"):
                        continue
                    out[k].append(batch[k][j])

                out["choices"].append(new_choices)
                out["answer"].append(new_gold)
                out["perm_id"].append("_".join(map(str, perm)))
                # out["orig_idx"].append(indices[j])

        return out


    def load_data(self):

        
        dataset_id, dataset_split = self.dataset_config.dataset_id, self.dataset_config.split
        if self.io_config.verbose_mode:
            print(f"Loading {dataset_split} split of Dataset: {dataset_id}")

        ds = load_dataset(dataset_id, 'all', split=dataset_split)
        # allowed_categories = {"health", "biology"}
        # ds = ds.filter(lambda x: x["category"] in allowed_categories)
        ds = ds.filter(lambda x: len(x['choices']) == 4)
        ds = ds.map(self.permute_choices_batch, with_indices=True, num_proc=self.n_cpu_cores, batched=True, batch_size=128, load_from_cache_file=False)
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

    def post_process(self, example):
        example['ground_truth'] = chr(65 + example['answer'])
        model_output = example['llm_response']
        llm_answer_content = model_output['message_content']
        try:
            if self.io_config.apply_json_repair:
                llm_answer_content = repair_json(llm_answer_content)
            
            llm_answer_dict = json.loads(llm_answer_content)
            example['predicted_answer'] = llm_answer_dict['answer']
            example['predicted_answer'] = example['predicted_answer'].upper()
        except Exception as e:
                example['predicted_answer'] = f"Exception {str(e)} occured for following response:\n{llm_answer_content}"
            
        return example

