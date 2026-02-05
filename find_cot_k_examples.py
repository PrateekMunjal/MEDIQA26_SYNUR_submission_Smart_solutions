from datasets import load_from_disk

fpath="mediqa_results_devset_stage3_transcript/stage_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs_k_15_results_step2.json"
hf = load_from_disk("json", dataset_path={"train": fpath})['train']

breakpoint()