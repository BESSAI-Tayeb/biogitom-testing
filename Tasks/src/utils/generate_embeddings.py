from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import pandas as pd
from transformers import AutoModel, AutoTokenizer

def generate_embeddings(embedding_model, dataset):
    """
    Generate embeddings for the dataset using the specified embedding model.

    Args:
        embedding_model (str): Name of the embedding model. Supported models:
            - all-MiniLM-L6-v2
            - all-mpnet-base-v2
            - biobert-base-cased-v1.2
            - SapBERT-from-PubMedBERT-fulltext
            - bert-base-nli-mean-tokens
        dataset (pd.DataFrame): Dataset for which embeddings are generated.

    Returns:
        pd.DataFrame: Dataset with embeddings.
    """
    print(f"Generating embeddings using {embedding_model}...")
    
    # Get text data from dataset (assuming it has a 'text' column)
    texts = dataset['text'].tolist()
    
    # Generate embeddings based on the specified model
    if embedding_model in ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "bert-base-nli-mean-tokens"]:
        # Use SentenceTransformer for these models
        model = SentenceTransformer(embedding_model)
        embeddings = model.encode(texts, convert_to_tensor=False)
        
    elif embedding_model == "biobert-base-cased-v1.2":
        # Use BioBERT with mean pooling
        tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
        model = AutoModel.from_pretrained("dmis-lab/biobert-v1.1")
        
        # Generate embeddings in batches
        embeddings = []
        batch_size = 32
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, 
                             max_length=128, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                # Mean pooling
                batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        
    elif embedding_model == "SapBERT-from-PubMedBERT-fulltext":
        # Use SapBERT with mean pooling
        tokenizer = AutoTokenizer.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
        model = AutoModel.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
        
        # Generate embeddings in batches
        embeddings = []
        batch_size = 32
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, 
                             max_length=128, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                # Mean pooling
                batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        
    else:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")
    
    # Add embeddings to dataset
    dataset["embeddings"] = list(embeddings)
    
    return dataset