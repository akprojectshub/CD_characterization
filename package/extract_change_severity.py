import os.path
import pandas as pd
from collections import defaultdict
import pm4py
from pm4py.objects.process_tree.utils import generic
from pm4py.objects.log.util.filtering_utils import keep_one_trace_per_variant


def jaccard_similarity(set1, set2):
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    if union == 0:
        return 1  # identical empty sets
    return intersection / union


def calc_dfg_from_event_log(event_log):
    beh_repr = []

    for trace_id, trace in enumerate(event_log):
        for event_id, event in enumerate(trace):
            if event_id > 0 and event_id + 1 < len(trace):
                directly_follows = (trace[event_id - 1]['concept:name'],
                                    trace[event_id]['concept:name'])
                beh_repr.append(directly_follows)

    beh_repr = set(beh_repr)

    return beh_repr


def get_process_tree_object_from_str(tree_str):
    process_tree_str = tree_str.replace("*tau*", "tau")
    process_tree_object = generic.parse(process_tree_str)
    return process_tree_object


def get_directly_follows_from_process_tree(tree):
    parameters = {"no_traces": 100000}
    log = pm4py.algo.simulation.playout.process_tree.variants.basic_playout.apply(tree, parameters)
    trace_variants = keep_one_trace_per_variant(log)
    directly_follows = calc_dfg_from_event_log(trace_variants)
    return directly_follows


def extract_dfs(tree_str):
    process_tree = get_process_tree_object_from_str(tree_str)
    dfs = get_directly_follows_from_process_tree(process_tree)
    return dfs

def calc_change_severity(group):
    tree_before = group.loc[group['drift_sub_attribute'] == "process_tree_before", 'value'].values[0]
    tree_after = group.loc[group['drift_sub_attribute'] == "process_tree_after", 'value'].values[0]
    dfs_before = extract_dfs(tree_before)
    dfs_after = extract_dfs(tree_after)
    change_severity = 1 - jaccard_similarity(dfs_before, dfs_after)
    return change_severity

def detect_change_severity(file_path):
    """Detect change patterns from the CSV file."""
    activity_counts = defaultdict(lambda: {
        'log_name': str(), 'drift_id': int(), 'change_id': int(),
        'moved': 0, 'added': 0, 'deleted': 0
    })

    df = pd.read_csv(file_path)

    values_to_keep = ['process_tree_before', 'process_tree_after']
    filtered_df = df[df['drift_sub_attribute'].isin(values_to_keep)]
    group_columns = ["log_name", "drift_or_noise_id", "drift_attribute"]
    results = []
    for change_id, group in filtered_df.groupby(group_columns):
        print(change_id)
        change_severity = calc_change_severity(group)
        change_id_1, change_id_2, change_id_3 = change_id
        results.append({
            "log_name": change_id_1,
            "drift": change_id_2,
            "change_id": change_id_3,
            "change_severity": change_severity
        })

    # Convert the results list to a DataFrame
    results_df = pd.DataFrame(results)

    return results_df


def assign_category(row):
    """Assign a category based on the pattern of changes."""
    if row['change_severity'] <= 0.2:
        return '1'
    elif row['change_severity'] <= 0.3:
        return '2'
    elif row['change_severity'] <= 0.4:
        return '3'
    elif row['change_severity'] <= 0.5:
        return '4'
    else:
        return '5'


# def assign_category(row):
#     """Assign a category based on the pattern of changes."""
#     if row['change_severity'] <= 0.1:
#         return '1'
#     elif row['change_severity'] <= 0.2:
#         return '2'
#     elif row['change_severity'] <= 0.3:
#         return '3'
#     elif row['change_severity'] <= 0.4:
#         return '4'
#     elif row['change_severity'] <= 0.5:
#         return '5'
#     elif row['change_severity'] <= 0.6:
#         return '6'
#     elif row['change_severity'] <= 0.7:
#         return '7'
#     elif row['change_severity'] <= 0.8:
#         return '8'
#     elif row['change_severity'] <= 0.9:
#         return '9'
#     else:
#         return '10'




def generate_change_severity_csv(file_path, output_file="change_severity.csv"):
    """Detect change patterns from the given CSV file and generate an output CSV."""
    try:
        df = pd.read_csv(f"{os.path.dirname(file_path)}/{output_file}")
    except:
        df = detect_change_severity(file_path)
        df = df.sort_values(by=df.columns[:3].tolist())
        df['change_severity'] = df.apply(assign_category, axis=1)
        df = df.groupby('log_name').agg({'change_severity': list})
        df = df.set_index("log_name")
        df.to_csv(f"{os.path.dirname(file_path)}/{output_file}", index=True)
    return df


if __name__ == "__main__":
    file_path = r"../evaluation_paper/data_collection/datasets_evaluation/drift_info.csv"
    df = detect_change_severity(file_path)
    df = df.sort_values(by=df.columns[:3].tolist())
    df['change_severity'] = df.apply(assign_category, axis=1)
    df = df.groupby('log_name').agg({'change_severity': list})
    #df = df.set_index("log_name")
    df.to_csv(f"{os.path.dirname(file_path)}/change_severity_10_groups.csv", index=True)