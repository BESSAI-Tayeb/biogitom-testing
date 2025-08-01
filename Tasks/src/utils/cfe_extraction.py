import os
import argparse
from models.cfe_models import cfe_sapbert, cfe_sentencesapbert

def extract_cfe(task, model_type):
    """
    Perform CFE extraction using the specified model.

    Args:
        task (str): The task identifier (e.g., 'pharm', 'neoplas').
        model_type (str): The CFE model to use ('sapbert' or 'sentencesapbert').
    """
    base_dir = "../../../biogitom"  # Base directory for datasets and tasks
    dataset_dir = os.path.join(base_dir, "Datasets", task)  # Dataset directory

    # Define paths for source and target OWL files
    src_file_path = os.path.join(dataset_dir, f"snomed.{task}.owl")
    tgt_file_path = os.path.join(dataset_dir, f"ncit.{task}.owl")

    # Select the model
    if model_type == "sapbert":
        model = cfe_sapbert
    elif model_type == "sentencesapbert":
        model = cfe_sentencesapbert
    else:
        raise ValueError("Invalid model type. Choose 'sapbert' or 'sentencesapbert'.")

    # Perform extraction
    print(f"Extracting concepts from source ontology using {model_type}...")
    class_dict = model.extract_nodes(src_file_path)

    print("Extracting relationships from source ontology...")
    links = model.extract_links(src_file_path, class_dict)

    print("Generating embeddings...")
    concat_labels = [", ".join(labels) for labels in class_dict.values()]
    embeddings = model.gen_embeddings(concat_labels)

    print("Saving results...")
    model.save_results(class_dict, embeddings, links, src_file_path)

    print("Processing completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform CFE extraction using specified model.")
    parser.add_argument("task", type=str, help="Task identifier (e.g., 'pharm', 'neoplas').")
    parser.add_argument("model_type", type=str, choices=["sapbert", "sentencesapbert"], help="CFE model to use.")
    args = parser.parse_args()

    extract_cfe(args.task, args.model_type)
