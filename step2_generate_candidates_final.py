from datasets import load_dataset
import pickle
import os
import numpy as np
import ast
from json_repair import repair_json
import sys
from tqdm import tqdm

tf_idf_artifact = None

# with open("tfidf_description_artifact_retriever.pkl", "rb") as f:
#     tf_idf_artifact = pickle.load(f)

with open("tfidf_artifact_retriever.pkl", "rb") as f:
    tf_idf_artifact = pickle.load(f)

def build_query(concept, evidence):
    return (concept + " " + evidence).lower()

def retrieve_candidates(concept, evidence, X, field_ids, vectorizer, top_k):
    query = build_query(concept, evidence)
    qvec = vectorizer.transform([query])          # shape: (1, vocab)
    scores = (qvec @ X.T).toarray()[0]             # cosine similarity

    # sort by similarity
    top_idx = np.argsort(scores)[::-1]

    # keep only positive matches
    results_scores = [
        (field_ids[i], scores[i])
        for i in top_idx[:top_k]
        if scores[i] > 0
    ]

    results = [x[0] for x in results_scores]
    result_scores = [x[1] for x in results_scores]

    return results, result_scores

def make_add_candidate_keys(top_k):

    def add_candidate_keys(example):
        if 'observations' in example:
            example['observations_ids'] = [x['id'] for x in ast.literal_eval(example['observations'])]
        try:
            concept_evidence_responses = ast.literal_eval(repair_json(example['llm_response']['message_content']))
        except Exception as e:
            breakpoint()
        example['predicted_responses'] = concept_evidence_responses
        all_candidates = set()
        X = tf_idf_artifact['X']
        vectorizer = tf_idf_artifact['vectorizer']
        field_ids = tf_idf_artifact['field_ids']
        metadata_map = tf_idf_artifact['metadata_map']

        if {'concept': '....', 'evidence': '....'} in concept_evidence_responses:
            concept_evidence_responses = concept_evidence_responses[1:]
        for c in concept_evidence_responses:
            if not isinstance(c, dict):
                continue
            hits, hitscores = retrieve_candidates(
                c.get("concept", ""),
                c.get("evidence", ""),
                X,
                field_ids,
                vectorizer,
                top_k=top_k
            )
            all_candidates.update(hits)
        
        score_map = {}
        for h,hscore in zip(hits, hitscores):
            hid = str(h)
            if hid not in score_map:
                score_map[hid] = float(hscore)

        example['candidate_keys'] = list(all_candidates)
        example['candidate_scores'] = score_map
        example['candidate_keys_metadata'] = [metadata_map[str(x)] for x in all_candidates]

        gold = set(example['observations_ids'])
        pred = set(example['candidate_keys'])

        tp = len(gold & pred)

        recall = 100.0 * tp / len(gold) if len(gold) > 0 else 0.0
        precision = 100.0 * tp / len(pred) if len(pred) > 0 else 0.0

        example[f"recall@k_{top_k}"] = recall
        example[f"precision@k_{top_k}"] = precision
        example[f"n_candidates@k_{top_k}"] = len(pred)
        example["n_observations"] = len(gold)

        example["missed_gold"] = list(gold - pred) if gold - pred else ["__NONE__"]
        return example

    return add_candidate_keys

if __name__ == "__main__":
    
    
    top_k=int(sys.argv[1])
    step1_results_path = sys.argv[2]
    print("Working on: ", step1_results_path)
    print("topk", top_k)
    # step1_results_path = "/home/prateek/projects/mediqa_2026/mediqa_results_dev_new/run_1/gpt-oss-120b/zero_shot_cot/raw_llm_outputs.json"
    step2_results_fname = os.path.basename(step1_results_path).split(".json")[0]
    step2_results_path = os.path.join(os.path.abspath(os.path.join(step1_results_path, "..")), f"{step2_results_fname}_k_{top_k}_results_step2.json")

    step1_results = load_dataset("json", data_files={"train": step1_results_path})['train']

    add_fn = make_add_candidate_keys(top_k)
    # for i in tqdm(range(len(step1_results))):
    #     example = step1_results[i]
    #     add_fn(example)

    # breakpoint()
    step2_results_hf = step1_results.map(add_fn, num_proc=100, desc="Candidate Retrieval", load_from_cache_file=False)
    # step2_results_hf = step1_results.map(add_candidate_keys, num_proc=100, desc="Candidate Retrieval", load_from_cache_file=False)
    
    print("[True] Avg observations: ", np.mean(step2_results_hf['n_observations']))
    
    print(f"[K={top_k}] Average_recall_rate: ", np.mean(step2_results_hf[f'recall@k_{top_k}']))
    print(f"[K={top_k}] Average_precision_rate: ", np.mean(step2_results_hf[f'precision@k_{top_k}']))
    print(f"[K={top_k}] Average_candidates: ", np.mean(step2_results_hf[f'n_candidates@k_{top_k}']))

    step2_results_hf.to_json(step2_results_path, lines=True)
    print("Step2 results saved at path: ", step2_results_path)