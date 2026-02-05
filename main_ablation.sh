model_id="moonshotai/Kimi-K2-Instruct" 

base_output='/home/prateek/projects/mediqa_2026/mediqa_results_dev_new'
type_choice='zero_shot_cot'
vllm_model_name='Kimi-K2-Instruct' #'gpt-oss-120b'
ds_path="/home/prateek/projects/mediqa_2026"

## Stage2 params
topk=15
###


################## STAGE 1 ########
# Convert CLINICAL TRANSCRIPT INTO Observation and Evidences

python runner.py run \
--benchmark='mediqa_synur' \
--port=8000 \
--path=$ds_path \
--split='dev' --verbose_mode=True \
--type=$type_choice \
--deployed_model=$vllm_model_name \
--model_id=$model_id \
--apply_json_repair True --only_raw_preds True \
--max_tokens 8000 \
--output_path "${base_output}/stage_1"

######### STAGE 2: Retrieve Keys using TF-IDF
for topk in 5 10 15 20 25 30 35 40 45 50 55 65 70 75 80 85 90
do
    echo "Running STAGE2: Retrieval Keys Step | top_k=${topk}"
    stage1_results_path="${base_output}/stage_1/${vllm_model_name}/${type_choice}/raw_llm_outputs.json"
    python step2_generate_candidates_final.py $topk $stage1_results_path
    echo "============================"
done