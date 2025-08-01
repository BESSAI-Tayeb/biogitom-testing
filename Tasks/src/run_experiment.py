import os
import importlib



# === Dataset experiment launcher ===
ontologies = ["body"]  # Add more as needed
data_folder = "Tasks"
utils_folder = "utils"

for ontology in ontologies:
    print(f"\n=== Processing ontology: {ontology} ===")
    dataset_path = os.path.join(data_folder, ontology, "Data")
    results_path = os.path.join(data_folder, ontology, "Results")
    os.makedirs(results_path, exist_ok=True)

    # Dynamically import the dataset-specific utils script
    utils_module_name = f"utils.{ontology}"
    try:
        dataset_utils = importlib.import_module(utils_module_name)
    except ModuleNotFoundError:
        print(f"No utils script found for {ontology}, skipping.")
        continue

    # Launch the main workflow for this dataset
    if hasattr(dataset_utils, "run_full_pipeline"):
        print("Launching full pipeline for ontology...")
        dataset_utils.run_full_pipeline()
    else:
        print("No run_full_pipeline function found in utils script.")

print("\nExperiment completed.")
