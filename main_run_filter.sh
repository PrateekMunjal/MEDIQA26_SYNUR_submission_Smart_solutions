model_id="moonshotai/Kimi-K2-Instruct" #"deepseek-ai/DeepSeek-V3.1"
vllm_port=8000
MAX_TOKENS=8000
base_output='/home/prateek/projects/mediqa_2026/mediqa_results_devset_stage3_transcript_filter_2'
type_choice='zero_shot_cot'
vllm_model_name='Kimi-K2-Instruct' #"DeepSeek-V3.1" #'gpt-oss-120b'
ds_path="/home/prateek/projects/mediqa_2026"

## Stage2 params
topk=15
###


################## STAGE 1 ########
# Convert CLINICAL TRANSCRIPT INTO Observation and Evidences

python runner.py run \
--benchmark='mediqa_synur' \
--port=$vllm_port \
--path=$ds_path \
--split='dev' --verbose_mode=True \
--type=$type_choice \
--deployed_model=$vllm_model_name \
--model_id=$model_id \
--apply_json_repair True --only_raw_preds True \
--max_tokens $MAX_TOKENS \
--output_path "${base_output}/stage_1"

echo "Running STAGE2: Retrieval Keys Step | top_k=${topk}"
stage1_results_path="${base_output}/stage_1/${vllm_model_name}/${type_choice}/raw_llm_outputs.json"
python step2_generate_candidates_final.py $topk $stage1_results_path
echo "============================"

########### STAGE 2.5: Filter values from extracted EHR field
echo "Running STAGE2.5: Filter extracted EHR fields"
stage2_results_path="${base_output}/stage_1/${vllm_model_name}/${type_choice}/raw_llm_outputs_k_${topk}_results_step2.json"
python runner.py run \
    --benchmark='mediqa_synur_stage2_5' \
    --port=$vllm_port \
    --path=$stage2_results_path --verbose_mode=True \
    --type=$type_choice \
    --deployed_model=$vllm_model_name \
    --model_id=$model_id \
    --apply_json_repair True \
    --max_tokens $MAX_TOKENS \
    --output_path "${base_output}/stage_2_5"

########### STAGE3: LLM extract value from {observations, evidence} to EHR values
stage2_5_results_path="${base_output}/stage_2_5/${vllm_model_name}/${type_choice}/post_processed_outputs.json"
echo "Running STAGE3: Extract Values using LLM for retrieved Keys"
python runner.py run \
--benchmark='mediqa_synur_stage3_transcript' \
--port=$vllm_port \
--path=$stage2_5_results_path --verbose_mode=True \
--type=$type_choice \
--deployed_model=$vllm_model_name \
--model_id=$model_id \
--apply_json_repair True --only_raw_preds True \
--max_tokens $MAX_TOKENS \
--output_path "${base_output}/stage_3"

######### STAGE4: Post process results by adding metadata of key-values
echo "Running STAGE4: Postprocess Values using Metadata"
stage3_results_path="${base_output}/stage_3/${vllm_model_name}/${type_choice}/raw_llm_outputs.json"
stage4_save_path="${base_output}/stage_4/${vllm_model_name}/${type_choice}"

python step4_postprocess_final.py $stage3_results_path $stage4_save_path

######### STAGE5: Final Evaluation"
echo "Running STAGE5: Final Evaluation"
pred_path="${stage4_save_path}/pred.jsonl"
results_log_path="${base_output}/stage_4/${vllm_model_name}/${type_choice}/results.log"
python mediqa_synur_eval_script.py -r dev.jsonl -p $pred_path | tee $results_log_path