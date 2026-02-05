from datasets import load_dataset
import pickle
import os
import numpy as np
import ast
# from tfidf_analyze_metadata_description import retrieve_candidates as new_retrieve_candidates
# from tfidf_analyze_metadata_description import docs

top_k=15
tf_idf_artifact = None

# with open("tfidf_description_artifact_retriever.pkl", "rb") as f:
#     tf_idf_artifact = pickle.load(f)

with open("tfidf_artifact_retriever.pkl", "rb") as f:
    tf_idf_artifact = pickle.load(f)

# def build_query(concept, evidence):
#     return f"{concept} {concept} {evidence}".lower()

# def build_query(concept, evidence):
#     return (concept + " " + evidence).lower()

def retrieve_candidates(concept, evidence, X, field_ids, vectorizer, top_k=50):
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

    return results, results_scores

def add_candidate_keys(example):
    if 'observations' in example:
        example['observations_ids'] = [x['id'] for x in ast.literal_eval(example['observations'])]
    concept_evidence_responses = ast.literal_eval(example['llm_response']['message_content'])
    example['predicted_responses'] = concept_evidence_responses
    all_candidates = set()
    X = tf_idf_artifact['X']
    vectorizer = tf_idf_artifact['vectorizer']
    field_ids = tf_idf_artifact['field_ids']
    metadata_map = tf_idf_artifact['metadata_map']

    global_hit_scores = {}

    for c in concept_evidence_responses:

        hits, hitscores = retrieve_candidates(
            c["concept"],
            c.get("evidence", ""),
            X,
            field_ids,
            vectorizer,
            top_k=top_k
        )

        all_candidates.update(hits)

        # for current_hit, current_score in zip(hits, hitscores):

        #     if current_hit not in global_hit_scores:
        #         global_hit_scores[current_hit] = current_score
        #     else:
        #         if global_hit_scores[current_hit] < current_score:
        #             global_hit_scores[current_hit] = current_score

                    

    # sorted_items = sorted(
    #     global_hit_scores.items(),
    #     key=lambda x: x[1],
    #     reverse=True
    # )

    # all_candidates = [k for k, _ in sorted_items[:top_k]]
    # final_scores = [s for _, s in sorted_items[:top_k]]

        # hits = new_retrieve_candidates(
        #     c["concept"],
        #     c.get("evidence", ""),
        #     X,
        #     field_ids,
        #     vectorizer,
        #     docs,
        #     top_k=top_k
        # )
        # hits = [x['field_id'] for x in hits]

        
    
    example['candidate_keys'] = list(all_candidates)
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


if __name__ == "__main__":
    
    # step1_results_path = "/home/prateek/projects/mediqa_2026/mediqa_results/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"
    
    step1_results_path = "/home/prateek/projects/mediqa_2026/mediqa_results_dev_new/run_1/gpt-oss-120b/zero_shot_cot/raw_llm_outputs.json"
    step2_results_fname = os.path.basename(step1_results_path).split(".json")[0]
    step2_results_path = os.path.join(os.path.abspath(os.path.join(step1_results_path, "..")), f"{step2_results_fname}_k_{top_k}_results_step2.json")

    step1_results = load_dataset("json", data_files={"train": step1_results_path})['train']

    # example = step1_results[10]
    # example = add_candidate_keys(example)

    step2_results_hf = step1_results.map(add_candidate_keys, num_proc=100, desc="Candidate Retrieval", load_from_cache_file=False)
    
    print("[True] Avg observations: ", np.mean(step2_results_hf['n_observations']))
    
    print(f"[K={top_k}] Average_recall_rate: ", np.mean(step2_results_hf[f'recall@k_{top_k}']))
    print(f"[K={top_k}] Average_precision_rate: ", np.mean(step2_results_hf[f'precision@k_{top_k}']))
    print(f"[K={top_k}] Average_candidates: ", np.mean(step2_results_hf[f'n_candidates@k_{top_k}']))

    # step2_results_hf.to_json(step2_results_path, lines=True)
    # print("Step2 results saved at path: ", step2_results_path)