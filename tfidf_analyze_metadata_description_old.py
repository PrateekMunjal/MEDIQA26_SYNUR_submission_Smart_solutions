from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pickle


def build_label_corpus(metadata_list):
    docs, field_ids = [], []
    metadata_map = {}
    for mdata in metadata_list:
        text = mdata['name']
        if 'description' in mdata:
            text += " | " + mdata['description']
        # if 'value_enum' in mdata and mdata['value_enum']:
        #     text += " | possible values: " + ",".join(mdata['value_enum'])
        docs.append(text.lower())
        field_ids.append(mdata['id'])

        if mdata['id'] not in metadata_map:
            metadata_map[mdata['id']] = {k:v for k,v in mdata.items()}
    
    return docs, field_ids, metadata_map

def build_query(concept, evidence):
    return (concept + " " + evidence).lower()

def retrieve_candidates(concept, evidence, X, field_ids, vectorizer, top_k=15):
    query = build_query(concept, evidence)
    qvec = vectorizer.transform([query])          # shape: (1, vocab)
    scores = (qvec @ X.T).toarray()[0]             # cosine similarity

    # sort by similarity
    top_idx = np.argsort(scores)[::-1]

    # keep only positive matches
    results = [
        field_ids[i]
        for i in top_idx[:top_k]
        if scores[i] > 0
    ]
    return results

schema_ds = load_dataset("json", data_files={"train": "synur_schema_description.json"})
schema_list = [example for example in schema_ds['train']]

docs, field_ids, metadata_map = build_label_corpus(schema_list)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # important for phrases
    stop_words="english",
    min_df=1,
    norm="l2"                # ensures cosine similarity
)

# vectorizer = TfidfVectorizer(
#     ngram_range=(1, 3),
#     min_df=2,
#     max_df=0.95,
#     analyzer="word",
#     sublinear_tf=True,
#     stop_words="english",
#     norm="l2"  
# )

X = vectorizer.fit_transform(docs)

concept = "strong unpleasant urine odor"
evidence = "with a strong unpleasant odor"
candidates = retrieve_candidates(concept, evidence, X, field_ids, vectorizer, top_k=15)

# with open('tfidf_vectorizer.pkl', 'wb') as file:
#     pickle.dump(vectorizer, file)

# with open('metadata_map.pkl', 'wb') as file:
#     pickle.dump(metadata_map, file)


tf_idf_artifact = {
    "vectorizer": vectorizer,
    "X": X,
    "field_ids": field_ids,
    "metadata_map": metadata_map,
}

with open("tfidf_description_artifact_retriever.pkl", "wb") as f:
    pickle.dump(tf_idf_artifact, f)
