import sys
sys.path.append("/work/alexkrau/projects/concept-drift-characterization")

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from collections import defaultdict

import package.classes_axillary
from package import utilities as util
from package.utilities import create_eval_parameters, create_configuration_set


def get_detected_change_point_and_type(results, eval_parameters):
    log_name = eval_parameters['log_name']
    noise_level = eval_parameters['noise_level']
    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)
    change_points_log_name = results[condition].calc_change_index.tolist()
    if 'na' in change_points_log_name or len(change_points_log_name) == 0:
        change_points_log_name = []
        change_types_log_name = []
        change_drift_type_log_name = []
        change_drift_id_log_name = []

    else:
        change_points_log_name = [int(x) for x in results[condition].calc_change_index.tolist()]
        change_types_log_name = results[condition].calc_change_type.tolist()
        change_drift_type_log_name = results[condition].calc_drift_type.tolist()
        change_drift_id_log_name = results[condition].calc_drift_id.tolist()

    return list(
        zip(change_points_log_name, change_types_log_name, change_drift_type_log_name, change_drift_id_log_name))


def get_actual_change_point_and_type(gold_standard, eval_parameters):
    log_name = eval_parameters['log_name']
    change_points_log_name = gold_standard[gold_standard.log_name == log_name].change_point.values[0]
    change_types_log_name = gold_standard[gold_standard.log_name == log_name].change_type.values[0]
    change_drift_type_log_name = gold_standard[gold_standard.log_name == log_name].drift_type.values[0]
    change_drift_id_log_name = gold_standard[gold_standard.log_name == log_name].drift_id.values[0]
    change_drift_id_log_name = [int(item.split('_')[1]) for item in change_drift_id_log_name if
                                item.startswith('drift')]

    return list(
        zip(change_points_log_name, change_types_log_name, change_drift_type_log_name, change_drift_id_log_name))


def create_global_accuracy_dict(
        change_types: List[str],
        measure: List[str],
        noise_levels: List[str]
) -> Dict[str, Dict[str, Dict[str, int]]]:
    # Initialize the main accuracy dictionary
    accuracy_dict_main = {}

    # Iterate over noise levels
    for key_noise in noise_levels:
        # Initialize accuracy dictionary for the current noise level
        accuracy_dict = {}

        # Iterate over change types
        for key in change_types:
            # Initialize accuracy sub-dictionary for the current change type
            accuracy_dict[key] = defaultdict(int)

            # Iterate over measures
            for subkey in measure:
                accuracy_dict[key][subkey] = 0

        # Assign the accuracy dictionary for the current noise level
        accuracy_dict_main[key_noise] = accuracy_dict

    return accuracy_dict_main


def calc_support(accuracy_dict):
    support = {}
    for noise_level, drift_types in accuracy_dict.items():
        for drift_type, metrics in drift_types.items():
            support[drift_type] = metrics['FN_TP']

    return support


def calc_total_accuracy(accuracy_dict):
    total_accuracy = {}

    for noise_level, drift_types in accuracy_dict.items():
        total_accuracy[noise_level] = {}
        for drift_type, metrics in drift_types.items():
            precision, recall, f1_score = calculate_metrics(metrics['TP'], metrics['FP'], metrics['FN_TP'])
            total_accuracy[noise_level][drift_type] = {'Recall': recall, 'Precision': precision, 'F1-Score': f1_score}

    return total_accuracy


def create_report(total_accuracy, support):
    df = pd.DataFrame(columns=pd.MultiIndex.from_tuples([], names=['Noise Level', 'Metric']))

    # Iterate through the dictionary and populate the DataFrame
    for noise_level, drift_types in total_accuracy.items():
        for drift_type, metrics in drift_types.items():
            for metric, value in metrics.items():
                col_name = (noise_level, metric)
                df.loc[drift_type, col_name] = value
    # Add support
    df[('support', 'support')] = df.index.get_level_values(0).map(support)

    # Reorder column names
    desired_order = pd.MultiIndex.from_tuples(
        [('support', 'support'),
         ('without_noise', 'Precision'),
         ('without_noise', 'Recall'),
         ('without_noise', 'F1-Score'),
         ('with_noise_5', 'Precision'),
         ('with_noise_5', 'Recall'),
         ('with_noise_5', 'F1-Score'),
         ('with_noise_10', 'Precision'),
         ('with_noise_10', 'Recall'),
         ('with_noise_10', 'F1-Score')])
    df = df[desired_order]

    # Add weighted evaluation measures by support
    weights = df['support', 'support']
    weighted_values = df.iloc[:, 1:] * weights[:, None] / weights.sum()

    # Add the final row with calculated weighted values
    df.loc['Weighted'] = [''] + round(weighted_values.sum(), 2).tolist()

    return df


def calculate_metrics(tp, fp, fn_tp):
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    recall = tp / fn_tp if fn_tp != 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    return round(precision, 2), round(recall, 2), round(f1_score, 2)


def jaccard(list1, list2):
    intersection = len(list(set(list1).intersection(list2)))
    union = (len(list1) + len(list2)) - intersection
    return float(intersection) / union


def jaccard_similarity(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0


def calculate_similarity_matrix(group1, group2):
    matrix = np.zeros((len(group1), len(group2)))

    for i, set1 in enumerate(group1):
        for j, set2 in enumerate(group2):
            matrix[i, j] = jaccard_similarity(set(set1), set(set2))

    return matrix


def find_best_assignment(group1, group2):
    if not group1 or not group2:
        return [], 0, group1, group2  # Return empty assignment, score, and unassigned groups if either group is empty

    similarity_matrix = calculate_similarity_matrix(group1, group2)
    row_ind, col_ind = linear_sum_assignment(-similarity_matrix)

    # best_assignment = list(zip(group1[row_ind], group2[col_ind]))
    best_assignment = [(group1[i], group2[j]) for i, j in zip(row_ind, col_ind)]
    best_score = similarity_matrix[row_ind, col_ind].sum()
    # Identify unassigned groups
    unassigned_group1 = [group1[i] for i in range(len(group1)) if i not in row_ind]
    unassigned_group2 = [group2[j] for j in range(len(group2)) if j not in col_ind]

    return best_assignment, best_score, unassigned_group1, unassigned_group2


def create_list_of_sets_with_the_same_drift_type(drift_info_actual, eval_foc):
    # Create a dictionary to group numbers by their first integer
    drift_info_actual_focus = [item for item in drift_info_actual if item[2] == eval_foc]

    if drift_info_actual_focus:
        grouped_data = {}
        for tup in drift_info_actual_focus:
            key = tup[-1]
            value = tup[0]

            if key not in grouped_data:
                grouped_data[key] = set()

            grouped_data[key].add(value)

        # Convert the dictionary values to a list of sets
        result = list(grouped_data.values())
    else:
        result = []
    return result


def main(results_file_name):
    print(f"Evaluation Step 3: grouped drift type detection accuracy")
    # load gold standard and detected drifts
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)
    results = pd.read_csv(Path(dir_input, results_file_name))
    eval_configs = create_configuration_set(gold_standard, results)

    eval_focus = ['sudden', 'gradual', 'incremental', 'recurring']
    measures = ['TP', 'FP', 'FN_TP']
    noise_levels = list(set([item[-1] for item in eval_configs]))
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures, noise_levels)

    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)
        change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
        change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)

        for eval_foc in eval_focus:
            actual = create_list_of_sets_with_the_same_drift_type(change_points_and_types_actual, eval_foc)
            detected = create_list_of_sets_with_the_same_drift_type(change_points_and_types_detected, eval_foc)
            best_assignment, best_score, actual_unassigned, detected_unassigned = find_best_assignment(actual, detected)

            tp = round(best_score, 2)
            fn_tp = len(actual)
            fp = len(detected_unassigned)
            accuracy_dict[eval_config[-1]][eval_foc]['TP'] += tp
            accuracy_dict[eval_config[-1]][eval_foc]['FP'] += fp
            accuracy_dict[eval_config[-1]][eval_foc]['FN_TP'] += fn_tp

    total_accuracy = calc_total_accuracy(accuracy_dict)
    support = calc_support(accuracy_dict)
    report = create_report(total_accuracy, support)
    report.to_csv(f'{dir_output}/{results_file_name[:-4]}' + '_evaluation_grouped_formatted.csv', index=True)

    return accuracy_dict


if __name__ == '__main__':
    timing = package.classes_axillary.ExecutionTiming()

    results_file_names = ['results_datasets_evaluation_approach_step_3.csv',
                          'results_datasets_evaluation_approach_steps_2_3.csv']
    path_to_drift_info = Path('data_collection', 'datasets_evaluation', 'drift_info.csv')
    dir_input = Path('../output')
    dir_output = Path('../output')
    #dir_output.mkdir(parents=True, exist_ok=True)

    for results_file_name in results_file_names:

        main(results_file_name)

    timing.report_end()
    sys.exit()
