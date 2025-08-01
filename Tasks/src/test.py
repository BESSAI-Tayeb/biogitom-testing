import os
import pandas as pd
import torch
from torch_geometric.utils import to_undirected
from utils.train_model import train_model
from models.train_models.gat import GAT
from utils.omim2ordo import adjacency_matrix_to_undirected_edge_index, select_rows_by_index, contrastive_loss

# Paths and constants
ontology = "omim2ordo"
data_folder = "Tasks"
dataset_path = os.path.join(data_folder, ontology, "Data")
results_path = os.path.join(data_folder, ontology, "test_results")
os.makedirs(results_path, exist_ok=True)

# File paths
src_emb_path = os.path.join(dataset_path, "omim_Sentence_SapBERT_emb.csv")
tgt_emb_path = os.path.join(dataset_path, "ordo_Sentence_SapBERT_emb.csv")
src_adj_path = os.path.join(dataset_path, "omim_adjacence.csv")
tgt_adj_path = os.path.join(dataset_path, "ordo_adjacence.csv")
train_file = os.path.join(dataset_path, "omim2ordo_train.csv")

# Load embeddings
print("Loading embeddings...")
src_emb_df = pd.read_csv(src_emb_path, index_col=0)
tgt_emb_df = pd.read_csv(tgt_emb_path, index_col=0)
x_src = torch.FloatTensor(src_emb_df.to_numpy())
x_tgt = torch.FloatTensor(tgt_emb_df.to_numpy())

# Load adjacency matrices and convert to edge indices
src_adj = pd.read_csv(src_adj_path, index_col=0).values.tolist()
tgt_adj = pd.read_csv(tgt_adj_path, index_col=0).values.tolist()
edge_src = adjacency_matrix_to_undirected_edge_index(src_adj)
edge_tgt = adjacency_matrix_to_undirected_edge_index(tgt_adj)

# Load training pairs
train_df = pd.read_csv(train_file, index_col=0)
tensor_term1 = torch.from_numpy(train_df['SrcEntity'].values.astype(int)).type(torch.LongTensor)
tensor_term2 = torch.from_numpy(train_df['TgtEntity'].values.astype(int)).type(torch.LongTensor)
tensor_score = torch.from_numpy(train_df['Score'].values.astype(float)).type(torch.FloatTensor)

# Initialize GAT model
in_channels = x_src.shape[1]
out_channels = 128
model = GAT(in_channels, out_channels)

# Training loop (minimal, 10 epochs)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
x_src = x_src.to(device)
x_tgt = x_tgt.to(device)
edge_src = edge_src.to(device)
edge_tgt = edge_tgt.to(device)
tensor_term1 = tensor_term1.to(device)
tensor_term2 = tensor_term2.to(device)
tensor_score = tensor_score.to(device)

print("Starting training of GAT model...")
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.train()
for epoch in range(10):
    optimizer.zero_grad()
    out_src = model(x_src, edge_src)
    out_tgt = model(x_tgt, edge_tgt)
    emb_src = select_rows_by_index(out_src, tensor_term1)
    emb_tgt = select_rows_by_index(out_tgt, tensor_term2)
    loss = contrastive_loss(emb_src, emb_tgt, tensor_score)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/10, Loss: {loss.item():.4f}")

# Save the trained model (optional)
torch.save(model.state_dict(), os.path.join(results_path, "gat_trained.pth"))
print("Training complete. Model saved.")

# Evaluate the model 
from utils.evaluate_model import evaluate_model
metrics = evaluate_model(results_path, [src_emb_path, tgt_emb_path], [src_adj_path, tgt_adj_path])
print("Evaluation complete. Metrics:")
print(metrics)

# Save results to CSV
results_df = pd.DataFrame(metrics, index=[0])
results_df.to_csv(os.path.join(results_path, "evaluation_results.csv"), index=False)