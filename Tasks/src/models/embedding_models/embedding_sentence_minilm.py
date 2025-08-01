# embedding_sentence_minilm.py
# Generate embeddings for ontology concepts using all-MiniLM-L6-v2 from HuggingFace/SentenceTransformers

import json
import pandas as pd
import numpy as np
import torch
import os
from sentence_transformers import SentenceTransformer

# === Configuration ===
task = "body"
base_dir = "../biogitom"  # Adjust as needed
dir = os.path.join(base_dir, "BioGITOM-VLDB", task)
dataset_dir = os.path.join(base_dir, "Datasets", task)
data_dir = os.path.join(dir, "Data")

src_class = os.path.join(data_dir, "snomed.body_classes.json")
src_Emb = os.path.join(data_dir, "snomed.body_MiniLM_emb.csv")
tgt_class = os.path.join(data_dir, "fma.body_classes.json")
tgt_Emb = os.path.join(data_dir, "fma.body_MiniLM_emb.csv")

# === Model Loading ===
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def gen_embeddings(sentences, batch_size=32, use_gpu=True):
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    model.to(device)
    all_embeddings = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i+batch_size]
        with torch.no_grad():
            embs = model.encode(batch, convert_to_numpy=True, device=device, batch_size=batch_size, normalize_embeddings=False)
        all_embeddings.append(embs)
        torch.cuda.empty_cache()
    return np.vstack(all_embeddings)

# === Embedding Generation for Source Ontology ===
with open(src_class, "r") as f:
    class_dict = json.loads(f.read())
concat_arr = [", ".join(list(x)) for x in class_dict.values()]
emb = gen_embeddings(concat_arr)
pd.DataFrame(emb).to_csv(src_Emb, index=False)

# === Embedding Generation for Target Ontology ===
with open(tgt_class, "r") as f:
    class_dict = json.loads(f.read())
concat_arr = [", ".join(list(x)) for x in class_dict.values()]
embtgt = gen_embeddings(concat_arr)
pd.DataFrame(embtgt).to_csv(tgt_Emb, index=False)
