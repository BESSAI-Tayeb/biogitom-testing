import os
import pandas as pd

def save_results(results, train_model_name, embedding_model_name, output_dir="Results"):
    """
    Save experiment results to a CSV file.

    Args:
        results (list of dict): List of dictionaries containing experiment results.
        train_model_name (str): Name of the train model.
        embedding_model_name (str): Name of the embedding model.
        output_dir (str): Directory to save the results. Defaults to "Results".

    Returns:
        None
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Construct the file name
    file_name = f"{train_model_name}_{embedding_model_name}_results.csv"
    file_path = os.path.join(output_dir, file_name)

    # Define the required columns and their order
    required_columns = [
        "dataset name", "precision", "recall", "F1 score", "Hits@1", "MRR", "execution time (s)"
    ]

    # Convert results to a DataFrame and ensure it contains only the required columns
    df = pd.DataFrame(results)[required_columns]

    # Save to CSV
    df.to_csv(file_path, index=False)
    print(f"Results saved to {file_path}")
