from datasets import load_dataset
import os
import ast
import pickle
import json

# save_path = "/home/prateek/projects/mediqa_2026/mediqa_results_val/stage_4"
# data_path = "/home/prateek/projects/mediqa_2026/mediqa_results_val/stage_3/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"

save_path = "/home/prateek/projects/mediqa_2026/mediqa_results_dev_new/stage_4_without_llmfilter"
data_path = "/home/prateek/projects/mediqa_2026/mediqa_results_dev_new/stage_3_without_llmfilter/run_1/gpt-oss-120b/zero_shot_cot/raw_llm_outputs.json"

## ONLY USED TO GET METADATA_MAP -- so don't worry it for description
tf_idf_artifact = None
with open("tfidf_artifact_retriever.pkl", "rb") as f:
    tf_idf_artifact = pickle.load(f)

os.makedirs(save_path, exist_ok=True)
save_path = os.path.join(save_path, "pred.jsonl")
hf = load_dataset("json", data_files={"train": data_path})
hf = hf['train']
n_rows = len(hf)

metadata_map = tf_idf_artifact['metadata_map']
fp = open(save_path, "w")
for example in hf:
    curr_observations = []
    try:
        pred_responses = ast.literal_eval(example['llm_response']['message_content'].replace('null', 'None'))
    except Exception as e:
        continue

    for resp in pred_responses:
        resp['id'] = str(resp['id'])
        curr_observations.append({"id": resp['id'], 'value_type': metadata_map[resp['id']]['value_type'], "name": metadata_map[resp['id']]['name'], "value": resp['value']})
    line_str = {"id": str(example['id']), "observations": curr_observations}
    fp.write(json.dumps(line_str, ensure_ascii=False) + "\n")
    # fp.write(f"{line_str}\n")
    # {"id": [SAMPLE ID], "observations": [{"id": "31", "value_type": "STRING", "name": "Secondary diagnosis", "value": "pneumonia"}, {"id": "93", "value_type": "SINGLE_SELECT", "name": "Oxygen delivery device", "value": "nasal cannula"}, ...]}

fp.close()