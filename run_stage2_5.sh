#!/bin/bash
# --sanity_check True \

model_id="moonshotai/Kimi-K2-Instruct" 
num_runs=1

# base_output='/home/prateek/projects/mediqa_2026/mediqa_results_val/stage_3'
base_output='/home/prateek/projects/mediqa_2026/mediqa_results_dev_new/stage_2_5_score'
type_choice='zero_shot_cot'
vllm_model_name='Kimi-K2-Instruct'
# ds_id='cais/mmlu' #'TIGER-Lab/MMLU-Pro' 'HuggingFaceH4/MATH-500'
ds_path="/home/prateek/projects/mediqa_2026/old_results/mediqa_results_dev_new/run_1/gpt-oss-120b/zero_shot_cot/raw_llm_outputs_k_15_results_step2.json"
# ds_path="mediqa_results_val/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs_k_15_results_step2.json"
# "/home/prateek/projects/mediqa_2026"

for run_idx in $(seq 1 $num_runs)
do

    echo "Run #$run_idx for $type_choice"

    python runner.py run \
    --benchmark='mediqa_synur_stage2_5' \
    --port=8000 \
    --path=$ds_path --verbose_mode=True \
    --type=$type_choice \
    --deployed_model=$vllm_model_name \
    --model_id=$model_id \
    --apply_json_repair True \
    --max_tokens 8000 \
    --output_path "${base_output}/run_${run_idx}"

    # python runner.py run \
    # --benchmark='mediqa_synur_stage3_transcript' \
    # --port=8000 \
    # --path=$ds_path \
    # --split='train' --verbose_mode=True \
    # --type=$type_choice \
    # --deployed_model=$vllm_model_name \
    # --model_id=$model_id \
    # --apply_json_repair True --only_raw_preds True \
    # --max_tokens 8000 \
    # --output_path "${base_output}_transcript/run_${run_idx}"
done