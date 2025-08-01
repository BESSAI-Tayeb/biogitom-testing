import pandas as pd
from collections import defaultdict

def evaluate_model(model, dataset, pred_file=None, train_file=None, test_file=None, k=1, threshold=0.0):
    """
    Evaluate a model on a given dataset using Top-K precision, recall, and F1.
    If pred_file, train_file, and test_file are provided, use them for evaluation (as in omim2ordo.py).
    Otherwise, return placeholder metrics.
    """
    if pred_file and train_file and test_file:
        # === Step 1: Load input files ===
        df = pd.read_csv(pred_file, sep='\t', encoding='utf-8')
        df.columns = df.columns.str.strip()
        train_df = pd.read_csv(train_file, sep="\t", encoding='utf-8')
        train_df.columns = train_df.columns.str.strip()
        test_df = pd.read_csv(test_file, sep="\t", encoding='utf-8')
        test_df.columns = test_df.columns.str.strip()

        # === Step 2: Remove URIs only present in the training set ===
        train_uris = set(train_df['SrcEntity']) | set(train_df['TgtEntity'])
        test_uris = set(test_df['SrcEntity']) | set(test_df['TgtEntity'])
        uris_to_exclude = train_uris - test_uris
        df = df[~(df['SrcEntity'].isin(uris_to_exclude) | df['TgtEntity'].isin(uris_to_exclude))].reset_index(drop=True)

        # === Step 3: Keep only source entities from the test set ===
        src_entities_test = set(test_df['SrcEntity'])
        df = df[df['SrcEntity'].isin(src_entities_test)].reset_index(drop=True)

        # === Step 4: Convert score column to float and sort ===
        df['Score'] = df['Score'].apply(lambda x: float(x.strip("[]")) if isinstance(x, str) else float(x))
        df_sorted = df.sort_values(by='Score', ascending=False).reset_index(drop=True)

        # === Step 5: Apply 1-to-1 constraint (greedy strategy with optional threshold)
        matched_sources = set()
        matched_targets = set()
        result = []
        for _, row in df_sorted.iterrows():
            src, tgt, score = row['SrcEntity'], row['TgtEntity'], row['Score']
            if src not in matched_sources and tgt not in matched_targets and score >= threshold:
                matched_sources.add(src)
                matched_targets.add(tgt)
                result.append((src, tgt, score))

        # === Step 6: Create and save Top-K prediction dataframe
        matching_results_df = pd.DataFrame(result, columns=['SrcEntity', 'TgtEntity', 'Score'])
        # No file saving here, just use in memory

        # === Step 7: Build reference dictionary from test set
        ref_dict = defaultdict(set)
        for _, row in test_df.iterrows():
            ref_dict[row['SrcEntity']].add(row['TgtEntity'])

        # === Step 8: Select Top-K predictions for each source entity
        matching_results_df['Score'] = matching_results_df['Score'].astype(float)
        topk_df = matching_results_df.sort_values(by='Score', ascending=False).groupby('SrcEntity').head(k)

        # === Step 9: Compute Precision@K, Recall@K, F1@K
        total_tp = total_pred = total_ref = 0
        for src, group in topk_df.groupby('SrcEntity'):
            predicted = set(group['TgtEntity'])
            true = ref_dict.get(src, set())
            tp = len(predicted & true)
            total_tp += tp
            total_pred += len(predicted)
            total_ref += len(true)

        precision = total_tp / total_pred if total_pred else 0.0
        recall = total_tp / total_ref if total_ref else 0.0
        f1 = 2 * precision * recall / (precision + recall + 1e-8) if precision + recall > 0 else 0.0

        return {
            f'Precision@{k}': round(precision, 3),
            f'Recall@{k}': round(recall, 3),
            f'F1@{k}': round(f1, 3)
        }
    else:
        print("No prediction files provided, could not evaluate model.")
        return None
