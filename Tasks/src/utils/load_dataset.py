import pandas as pd
import os
import json

def load_dataset(dataset_path):
    """
    Load the dataset from the given path.

    Args:
        dataset_path (str): Path to the dataset folder.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    data = {}
    
    # Load train set
    train_file = os.path.join(dataset_path, "body_train.csv")
    if os.path.exists(train_file):
        data["train"] = pd.read_csv(train_file)

    # Load candidate set
    cands_file = os.path.join(dataset_path, "body_cands.csv")
    if os.path.exists(cands_file):
        data["candidates"] = pd.read_csv(cands_file)

    # Load adjacency files
    for file in ["fma.body_adjacence.csv", "snomed.body_adjacence.csv"]:
        adj_file = os.path.join(dataset_path, file)
        if os.path.exists(adj_file):
            data[file] = pd.read_csv(adj_file)

    # Load class definitions
    for file in ["fma.body_classes.json", "snomed.body_classes.json"]:
        class_file = os.path.join(dataset_path, file)
        if os.path.exists(class_file):
            with open(class_file, "r") as f:
                data[file] = json.load(f)

    # Load train set
    train_file = os.path.join(dataset_path, "ncit2doid_train.csv")
    if os.path.exists(train_file):
        data["train"] = pd.read_csv(train_file)

    # Load candidate set
    cands_file = os.path.join(dataset_path, "ncit2doid_cands.csv")
    if os.path.exists(cands_file):
        data["candidates"] = pd.read_csv(cands_file)

    # Load adjacency files
    for file in ["doid_adjacence.csv", "ncit_adjacence.csv"]:
        adj_file = os.path.join(dataset_path, file)
        if os.path.exists(adj_file):
            data[file] = pd.read_csv(adj_file)

    # Load class definitions
    for file in ["doid_classes.json", "ncit_classes.json"]:
        class_file = os.path.join(dataset_path, file)
        if os.path.exists(class_file):
            with open(class_file, "r") as f:
                data[file] = json.load(f)

    # Load candidates with embeddings
    for file in ["doid_cands_with_embeddings.tsv", "ncit_cands_with_embeddings.tsv"]:
        cands_emb_file = os.path.join(dataset_path, file)
        if os.path.exists(cands_emb_file):
            data[file] = pd.read_csv(cands_emb_file, sep="\t")

    # Load train set
    train_file = os.path.join(dataset_path, "neoplas_train.csv")
    if os.path.exists(train_file):
        data["train"] = pd.read_csv(train_file)

    # Load candidate set
    cands_file = os.path.join(dataset_path, "neoplas_cands.csv")
    if os.path.exists(cands_file):
        data["candidates"] = pd.read_csv(cands_file)

    # Load adjacency files
    for file in ["ncit.neoplas_adjacence.csv", "snomed.neoplas_adjacence.csv"]:
        adj_file = os.path.join(dataset_path, file)
        if os.path.exists(adj_file):
            data[file] = pd.read_csv(adj_file)

    # Load class definitions
    for file in ["ncit.neoplas_classes.json", "snomed.neoplas_classes.json"]:
        class_file = os.path.join(dataset_path, file)
        if os.path.exists(class_file):
            with open(class_file, "r") as f:
                data[file] = json.load(f)

    # Load candidates with embeddings
    for file in ["ncit.neoplas_cands_with_embeddings.tsv", "snomed.neoplas_cands_with_embeddings.tsv"]:
        cands_emb_file = os.path.join(dataset_path, file)
        if os.path.exists(cands_emb_file):
            data[file] = pd.read_csv(cands_emb_file, sep="\t")

    # Load train set
    train_file = os.path.join(dataset_path, "omim2ordo_train.csv")
    if os.path.exists(train_file):
        data["train"] = pd.read_csv(train_file)

    # Load candidate set
    cands_file = os.path.join(dataset_path, "omim2ordo_cands.csv")
    if os.path.exists(cands_file):
        data["candidates"] = pd.read_csv(cands_file)

    # Load adjacency files
    for file in ["omim_adjacence.csv", "ordo_adjacence.csv"]:
        adj_file = os.path.join(dataset_path, file)
        if os.path.exists(adj_file):
            data[file] = pd.read_csv(adj_file)

    # Load class definitions
    for file in ["omim_classes.json", "ordo_classes.json"]:
        class_file = os.path.join(dataset_path, file)
        if os.path.exists(class_file):
            with open(class_file, "r") as f:
                data[file] = json.load(f)

    # Load candidates with embeddings
    for file in ["omim_cands_with_embeddings.tsv", "ordo_cands_with_embeddings.tsv"]:
        cands_emb_file = os.path.join(dataset_path, file)
        if os.path.exists(cands_emb_file):
            data[file] = pd.read_csv(cands_emb_file, sep="\t")

    # Load train set
    train_file = os.path.join(dataset_path, "pharm_train.csv")
    if os.path.exists(train_file):
        data["train"] = pd.read_csv(train_file)

    # Load candidate set
    cands_file = os.path.join(dataset_path, "pharm_cands.csv")
    if os.path.exists(cands_file):
        data["candidates"] = pd.read_csv(cands_file)

    # Load adjacency files
    for file in ["ncit.pharm_adjacence.csv", "snomed.pharm_adjacence.csv"]:
        adj_file = os.path.join(dataset_path, file)
        if os.path.exists(adj_file):
            data[file] = pd.read_csv(adj_file)

    # Load class definitions
    for file in ["ncit.pharm_classes.json", "snomed.pharm_classes.json"]:
        class_file = os.path.join(dataset_path, file)
        if os.path.exists(class_file):
            with open(class_file, "r") as f:
                data[file] = json.load(f)

    # Load candidates with embeddings
    for file in ["ncit.pharm_cands_with_embeddings.tsv", "snomed.pharm_cands_with_embeddings.tsv"]:
        cands_emb_file = os.path.join(dataset_path, file)
        if os.path.exists(cands_emb_file):
            data[file] = pd.read_csv(cands_emb_file, sep="\t")

    return data
