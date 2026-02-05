import json
from datasets import load_dataset
from json_repair import repair_json

def extract_description(example):
    try:
        llm_output = example['llm_response']['message_content']
        llm_output = repair_json(llm_output)
        llm_output = json.loads(llm_output)

        description = llm_output['description']
    except Exception as e:
        description = "None"
    
    example['description'] = description
    return example


orig_schema_path = "synur_schema.json"
new_schema_savepath = "synur_schema_description.json"

llm_desc_path = "/home/prateek/projects/mediqa_2026/mediqa_results_train/stage_0/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"
llm_desc_data = load_dataset("json", data_files=llm_desc_path)['train']

llm_desc_data = llm_desc_data.map(extract_description)

orig_schema = None
with open(orig_schema_path, "r") as fp:
    orig_schema = json.load(fp)

out_schema = []

for i,schema in enumerate(orig_schema):
    if schema['id'] == llm_desc_data[i]['id'] and llm_desc_data[i]['description']!='None':
        curr_schema = {k:v for k,v in schema.items()}
        curr_schema['description'] = llm_desc_data[i]['description']

        out_schema.append(curr_schema)

with open(new_schema_savepath, "w") as fp:
    json.dump(out_schema, fp, indent=2, ensure_ascii=False)

print(f"New schema saved at path: {new_schema_savepath}")