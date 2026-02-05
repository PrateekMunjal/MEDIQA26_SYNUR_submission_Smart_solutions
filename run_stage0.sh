#!/bin/bash
# --sanity_check True \

model_id="openai/gpt-oss-120b" #"moonshotai/Kimi-K2-Instruct" 
num_runs=1

base_output='/home/prateek/projects/mediqa_2026/mediqa_results_train/stage_0'
type_choice='zero_shot_cot'
vllm_model_name='gpt-oss-120b' #'Kimi-K2-Instruct'
# ds_id='cais/mmlu' #'TIGER-Lab/MMLU-Pro' 'HuggingFaceH4/MATH-500'
# ds_path="mediqa_results/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs_k_15_results_step2.json"
ds_path="/home/prateek/projects/mediqa_2026/synur_schema.json"
# "/home/prateek/projects/mediqa_2026"

for run_idx in $(seq 1 $num_runs)
do

    echo "Run #$run_idx for $type_choice"

    python runner.py run \
    --benchmark='mediqa_synur_stage0' \
    --port=8000 \
    --path=$ds_path \
    --split='train' --verbose_mode=True \
    --type=$type_choice \
    --deployed_model=$vllm_model_name \
    --model_id=$model_id \
    --apply_json_repair True --only_raw_preds True \
    --max_tokens 8000 \
    --output_path "${base_output}/run_${run_idx}"
done