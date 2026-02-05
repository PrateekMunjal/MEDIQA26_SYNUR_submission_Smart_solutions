from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pickle
import re
from rapidfuzz import fuzz


# -------------------------
# Text normalization
# -------------------------
def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9% ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------
# Build schema corpus
# (name + description ONLY)
# -------------------------
def build_label_corpus(metadata_list):
    docs = []
    field_ids = []
    metadata_map = {}

    for mdata in metadata_list:
        text = mdata["name"]
        if "description" in mdata and mdata["description"]:
            text += " " + mdata["description"]
        
        if 'value_enum' in mdata and mdata['value_enum']:
            text += " | " + ",".join(mdata['value_enum'])

        text = normalize_text(text)
        docs.append(text)
        field_ids.append(mdata["id"])
        metadata_map[mdata["id"]] = dict(mdata)

    return docs, field_ids, metadata_map


# -------------------------
# Build query
# -------------------------
def build_query(concept: str, evidence: str) -> str:
    return normalize_text(concept + " " + evidence)


# -------------------------
# Stage 1: TF-IDF retrieval
# -------------------------
def retrieve_tfidf_candidates(
    concept,
    evidence,
    X,
    field_ids,
    vectorizer,
    top_k=30
):
    query = build_query(concept, evidence)
    qvec = vectorizer.transform([query])
    scores = (qvec @ X.T).toarray()[0]

    top_idx = np.argsort(scores)[::-1][:top_k]

    return [
        (field_ids[i], scores[i], i)
        for i in top_idx
        if scores[i] > 0
    ]


# -------------------------
# Soft TF-IDF scoring
# -------------------------
def soft_tfidf_score(
    q_tokens,
    d_tokens,
    q_weights,
    d_weights,
    threshold=0.85
):
    score = 0.0
    for i, qt in enumerate(q_tokens):
        best = 0.0
        for j, dt in enumerate(d_tokens):
            sim = fuzz.ratio(qt, dt) / 100.0
            if sim >= threshold:
                best = max(best, sim * q_weights[i] * d_weights[j])
        score += best
    return score


# -------------------------
# Stage 2: TF-IDF + Soft TF-IDF
# -------------------------
def retrieve_candidates(
    concept,
    evidence,
    X,
    field_ids,
    vectorizer,
    docs,
    top_k=15
):
    tfidf_hits = retrieve_tfidf_candidates(
        concept, evidence, X, field_ids, vectorizer, top_k=30
    )

    analyzer = vectorizer.build_analyzer()
    vocab = vectorizer.vocabulary_

    query = build_query(concept, evidence)
    q_tokens = analyzer(query)
    q_vec = vectorizer.transform([query]).toarray()[0]
    q_weights = np.array([q_vec[vocab[t]] if t in vocab else 0 for t in q_tokens])

    reranked = []

    for fid, tfidf_score, idx in tfidf_hits:
        doc = docs[idx]
        d_tokens = analyzer(doc)
        d_vec = X[idx].toarray()[0]
        d_weights = np.array([d_vec[vocab[t]] if t in vocab else 0 for t in d_tokens])

        soft_score = soft_tfidf_score(
            q_tokens, d_tokens, q_weights, d_weights
        )

        reranked.append({
            "field_id": fid,
            "soft_tfidf_score": float(soft_score),
            "tfidf_score": float(tfidf_score)
        })

    reranked.sort(key=lambda x: x["soft_tfidf_score"], reverse=True)
    return reranked[:top_k]


# -------------------------
# Vectorizer
# -------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True,
    stop_words="english",
    token_pattern=r"(?u)\b[\w%]+\b"
)


# -------------------------
# Load schema + fit
# -------------------------
schema_ds = load_dataset(
    "json",
    data_files={"train": "synur_schema_description.json"}
)
schema_list = [dict(ex) for ex in schema_ds["train"]]

docs, field_ids, metadata_map = build_label_corpus(schema_list)
X = vectorizer.fit_transform(docs)


# -------------------------
# Example query
# -------------------------
concept = "strong unpleasant urine odor"
evidence = "with a strong unpleasant odor"

candidates = retrieve_candidates(
    concept,
    evidence,
    X,
    field_ids,
    vectorizer,
    docs,
    top_k=10
)

for c in candidates:
    print(c)


# -------------------------
# Save artifact
# -------------------------
tf_idf_artifact = {
    "vectorizer": vectorizer,
    "X": X,
    "field_ids": field_ids,
    "metadata_map": metadata_map,
}

with open("tfidf_description_artifact_retriever.pkl", "wb") as f:
    pickle.dump(tf_idf_artifact, f)
