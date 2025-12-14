import os
import sys
import pandas as pd
import package.classes_axillary
from cdrift.evaluation import getTP_FP, assign_changepoints
import numpy as np
from package import utilities as util, configurations as config
from package.utilities import create_eval_parameters, create_configuration_set
from pathlib import Path
import pickle
from sklearn.metrics import confusion_matrix, f1_score, classification_report, precision_score, recall_score
from typing import List
from package import extract_change_patterns as ext_change_patterns
from package import extract_change_severity as ext_change_severity
#project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#sys.path.append(project_dir)
import ast


def extract_unique_sorted_integers(df, column_name):
    integer_list = []

    # Iterate over each element in the specified column
    for row_data in df[column_name]:
        row_integers = []
        for item in row_data:
            integers = item.strip('[]').split(',')
            for integer in integers:
                row_integers.append(int(integer))

        row_integers_unique = list(set(row_integers))
        row_integers_unique_sorted = sorted(row_integers_unique)
        integer_list.append(row_integers_unique_sorted)

    df['change_point'] = integer_list
    del df[column_name]

    return df


def get_detected_change_point_and_type(results, eval_parameters):
    log_name = eval_parameters['log_name']
    noise_level = eval_parameters['noise_level']

    # complexity = eval_parameters['complexity']
    # condition = (results.log_name == log_name) & (results.eval_complexity == complexity) & (
    #    results.eval_noise_level == noise_level)
    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)
    change_points_log_name = results[condition].calc_change_index.tolist()
    if 'na' in change_points_log_name or len(change_points_log_name) == 0:
        change_points_log_name = []
        change_types_log_name = []
        change_drift_log_name = []
    else:
        change_points_log_name = [int(x) for x in results[condition].calc_change_index.tolist()]
        #change_points_log_name = [x if type(x) == int else round(eval(x)) for x in
        #                          results[condition].calc_change_index.tolist()]
        change_types_log_name = results[condition].calc_change_type.tolist()
        change_drift_log_name = results[condition].calc_drift_type.tolist()

    return list(zip(change_points_log_name, change_types_log_name, change_drift_log_name))


def get_actual_change_point_and_type(gold_standard, eval_parameters):
    log_name = eval_parameters['log_name']
    change_points_log_name = gold_standard[gold_standard.log_name == log_name].change_point.values[0]
    change_types_log_name = gold_standard[gold_standard.log_name == log_name].change_type.values[0]
    change_drift_log_name = gold_standard[gold_standard.log_name == log_name].drift_type.values[0]

    return list(zip(change_points_log_name, change_types_log_name, change_drift_log_name))


def calc_log_size(results, log_name):
    condition = (results.log_name == log_name)
    log_size = results[condition].log_size.values[0]
    return log_size


def update_global_accuracy_dict(accuracy_dict, eval_focus, TP, FP, FN_TP):
    accuracy_dict[eval_focus]['TP'] += TP
    accuracy_dict[eval_focus]['FP'] += FP
    accuracy_dict[eval_focus]['FN_TP'] += FN_TP
    return accuracy_dict


def create_global_accuracy_dict(change_types, measure):
    accuracy_dict = {}

    for key in change_types:
        accuracy_dict[key] = {}
        for subkey in measure:
            accuracy_dict[key][subkey] = 0

    return accuracy_dict


def get_precision(TP, FP):
    precision = np.where(TP + FP > 0, np.divide(TP, TP + FP), 0)
    return precision


def get_recall(TP, FN_TP):
    recall = np.where(FN_TP > 0, np.divide(TP, FN_TP), 0)
    return recall


def get_f1_score(precision, recall):
    try:
        f1_score = (2 * precision * recall) / (precision + recall)
        return f1_score
    except:
        print("Calculation of F1-Score resulted in division by 0.")
        f1_score = np.NaN

    return f1_score


def _weighted_f1_score(group):
    fn_tp_weighted_f1 = (group['F1_score'] * group['FN_TP']).sum() / group['FN_TP'].sum()
    return pd.Series({'Weighted_F1': fn_tp_weighted_f1})


def _get_weighted_F1_accuracy(report):
    # Group by 'noise_level', 'lag', and any other columns that are constant for each group
    grouped = report.groupby(['noise_level', 'lag'])

    # Apply the custom function to calculate the weighted F1 score for each group
    temp = grouped.apply(_weighted_f1_score).reset_index()

    weighted_F1_per_set = temp[temp.noise_level != 'with_noise_15']

    return weighted_F1_per_set


def main_hyperparameter(step):
    results = pd.read_csv(Path(dir_input, results_file_name))

    best_group_name = None
    best_weighted_F1_avg = 0.0
    best_report = pd.DataFrame()
    best_weighted_F1_per_set = pd.DataFrame()

    results_all = []

    grouping_condition = ['config_constant_alpha', 'config_noise', 'config_incremental', 'config_recurring', ]
    results_grouped_df = results.groupby(grouping_condition)

    # Iterate over the groups and perform operations
    i = 0
    for group_name, group_data in results_grouped_df:
        i += 1
        print(f"{i}/{len(results_grouped_df)} group: {group_name}", flush=True)
        report = main(step, evaluation_lags, results=group_data, save=False)

        weighted_F1_per_set = _get_weighted_F1_accuracy(report)
        weighted_F1_per_set_avg = np.mean(weighted_F1_per_set.Weighted_F1.values)

        if weighted_F1_per_set_avg > best_weighted_F1_avg:
            print(f"Better parameters found: {group_name}")
            print(weighted_F1_per_set)
            print(weighted_F1_per_set_avg)
            print()
            best_group_name = group_name
            best_weighted_F1_avg = weighted_F1_per_set_avg
            best_report = report
            best_weighted_F1_per_set = weighted_F1_per_set

        results_all.append({'group': group_name,
                            'accuracy': weighted_F1_per_set_avg,
                            'results_weighted': weighted_F1_per_set,
                            'results': report})
        timing.report_interim()

    file_name = Path(dir_output,
                     f'{results_file_name[:-4]}_best_report_step_{step}_{best_group_name}_{best_weighted_F1_avg}.csv')
    best_report.to_csv(file_name)
    file_name_agg = Path(dir_output,
                         f'{results_file_name[:-4]}_best_report_step_{step}_{best_group_name}_{best_weighted_F1_avg}_agg.csv')
    best_weighted_F1_per_set.to_csv(file_name_agg)
    file_name_pck = Path(dir_output, f'{results_file_name[:-4]}_interim_results_{step}.pkl')
    with open(file_name_pck, 'wb') as file:
        pickle.dump(results_all, file)

    print(best_group_name, best_weighted_F1_avg)
    print(best_report)
    print(best_weighted_F1_per_set)

    return best_group_name, best_weighted_F1_avg


def get_total_evaluation_results(evaluation_report, grouping = ['noise_level', 'method', 'lag', 'eval_focus']):
    aggregations = {
        'TP': 'sum',
        'FP': 'sum',
        'FN_TP': 'sum'}
    evaluation_report_agg = evaluation_report.groupby(grouping).agg(aggregations)

    evaluation_report_agg = evaluation_report_agg.assign(Precision=lambda x: get_precision(x['TP'], x['FP']))
    evaluation_report_agg = evaluation_report_agg.assign(Recall=lambda x: get_recall(x['TP'], x['FN_TP']))
    evaluation_report_agg = evaluation_report_agg.assign(F1_score=lambda x: get_f1_score(x['Precision'], x['Recall']))

    return evaluation_report_agg


def create_matching_tuples(cp_detected, cp_actual, lag_acc):
    # Get the matched changepoints using the provided assign_changepoints function
    cp_matched = assign_changepoints(cp_detected, cp_actual, lag_window=lag_acc)

    # Extract the detected and actual changepoints that are already matched
    detected_matched = {v[0] for v in cp_matched}
    actual_matched = {v[1] for v in cp_matched}

    # Collect changepoints from cp_detected that are not matched
    unmatched_detected = [(cp, np.NaN) for cp in cp_detected if cp not in detected_matched]

    # Collect changepoints from cp_actual that are not matched
    unmatched_actual = [(np.NaN, cp) for cp in cp_actual if cp not in actual_matched]

    # Combine unmatched detected, unmatched actual, and matched changepoints
    all_assignments = unmatched_detected + unmatched_actual + cp_matched

    return all_assignments


def get_TP_FP_FN_TP(match):
    if not np.isnan(match[0]) and not np.isnan(match[1]):
        return 1, 0, 1  # TP = 1, FP = 0, FN_TP = 1
    elif np.isnan(match[0]) and not np.isnan(match[1]):
        return 0, 0, 1  # TP = 0, FP = 0, FN_TP = 1
    elif not np.isnan(match[0]) and np.isnan(match[1]):
        return 0, 1, 0  # TP = 0, FP = 1, FN_TP = 0
    return 0, 0, 0  # Default case, in case of (np.nan, np.nan)


def add_change_patterns(change_points_and_types_actual, change_pattern):
    """Add change pattern values to change points, handling 'gradual_end' appropriately."""
    result = []
    index = 0
    for i, (point, point_type, point_type_desc) in enumerate(change_points_and_types_actual):
        if point_type == 'gradual_end':
            # Use the value from the previous tuple
            if result:  # Ensure that there is a previous value
                result.append(result[-1])
                index += 1# Append the last value
        else:
            # Add the current change pattern value
            result.append(change_pattern[i-index])

    # Combine the results with the original tuples
    final_result = [
        (point, point_type, point_type_desc, change)
        for (point, point_type, point_type_desc), change in zip(change_points_and_types_actual, result)
    ]

    return final_result


def evaluate_approach_step_1_by_pattern(step, evaluation_lags, results=None, option: str = 'change_pattern'):
    print(f"Evaluation Step 1: change point detection accuracy (by change pattern)")

    # load gold standard and detected drifts
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)

    # load change patterns
    if option == 'change_severity':
        additional_change_info = ext_change_severity.generate_change_severity_csv(path_to_drift_info, output_file="change_severity_10_groups.csv")
    else:
        additional_change_info = ext_change_patterns.generate_change_patterns_csv(path_to_drift_info)
    additional_change_info = additional_change_info.set_index("log_name")

    if results is None:
        results = pd.read_csv(Path(dir_input, results_file_name))

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)

    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)
        if eval_parameters is not None:
            change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)
            change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
            change_info_additional = additional_change_info.loc[eval_parameters['log_name'], option] if eval_parameters['log_name'] in additional_change_info.index else []
            change_info_additional = ast.literal_eval(change_info_additional)
            change_points_and_types_actual = add_change_patterns(change_points_and_types_actual, change_info_additional)
            detected_cp_selected = [item[0] for item in change_points_and_types_detected]
            actual_cp_selected = [item[0] for item in change_points_and_types_actual]
            for lag in evaluation_lags:
                log_size = calc_log_size(results, eval_parameters['log_name'])
                lag_acc = int(log_size / 100 * lag)
                matches = create_matching_tuples(detected_cp_selected, actual_cp_selected, lag_acc)
                for match in matches:
                    TP, FP, FN_TP = get_TP_FP_FN_TP(match)
                    if np.isnan(match[1]):
                        change_pattern_type = "na"
                    else:
                        change_pattern_type = [item[3] for item in change_points_and_types_actual if item[0] == match[1]][0]
                    precision = get_precision(TP, FP)
                    recall = get_recall(TP, FN_TP)
                    f1_score = get_f1_score(precision, recall)
                    evaluation_row = {'collection_name': eval_parameters['collection_name'],
                                      'log_name': eval_parameters['log_name'],
                                      'noise_level': eval_parameters['noise_level'],
                                      'complexity': eval_parameters['complexity'],
                                      'method': eval_parameters['method'],
                                      #'window_size': eval_parameters['window_size'],
                                      'detected_cp': match[0],
                                      'actual_cp': match[1],
                                      'change_pattern': change_pattern_type,
                                      'log_size': log_size,
                                      'lag': lag,
                                      'lag_indices': lag_acc,
                                      'TP': TP,
                                      'FP': FP,
                                      'FN_TP': FN_TP,
                                      'precision': precision,
                                      'recall': recall,
                                      'F1_score': f1_score}
                    evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],
                                                  ignore_index=True)

    evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_{option}.csv'), index=False)

    #groupings = [['method'], ['method', 'change_pattern'], ['method', 'change_pattern', 'noise_level']]
    groupings = [['method', 'change_pattern']]
    for group in groupings:
        evaluation_report_agg = get_total_evaluation_results(evaluation_report, grouping=group)
        evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_{option}_agg_group_{len(group)}.csv'),
                                     index=True)
    return evaluation_report_agg



def evaluate_approach_step_1(step, evaluation_lags, results=None, save: bool = True):
    print(f"Evaluation Step 1: change point detection accuracy")
    if step == 1:
        eval_focus = ['change_point']
    elif step == 2:
        eval_focus = ['sudden', 'gradual_start', 'gradual_end']
    elif step == 3:
        eval_focus = ['sudden', 'gradual', 'incremental', 'recurring']
    else:
        print("Invalid value. Exiting...")
        sys.exit()

    # trace global accuracy
    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    # load gold standard and detected drifts
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)

    if results is None:
        results = pd.read_csv(Path(dir_input, results_file_name))

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)

    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)
        if eval_parameters is not None:
            change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)
            change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)

            for eval_foc in eval_focus:
                actual_cp_selected = [item[0] for item in change_points_and_types_actual]
                detected_cp_selected = [item[0] for item in change_points_and_types_detected]

                for lag in evaluation_lags:
                    log_size = calc_log_size(results, eval_parameters['log_name'])
                    lag_acc = int(log_size / 100 * lag)
                    TP, FP = getTP_FP(detected_cp_selected, actual_cp_selected, lag_acc)
                    FN_TP = len(actual_cp_selected)
                    accuracy_dict = update_global_accuracy_dict(accuracy_dict, eval_foc, TP, FP, FN_TP)
                    precision = get_precision(TP, FP)
                    recall = get_recall(TP, FN_TP)
                    f1_score = get_f1_score(precision, recall)
                    evaluation_row = {'collection_name': eval_parameters['collection_name'],
                                      'log_name': eval_parameters['log_name'],
                                      'noise_level': eval_parameters['noise_level'],
                                      'complexity': eval_parameters['complexity'],
                                      'method': eval_parameters['method'],
                                      #'window_size': eval_parameters['window_size'],
                                      'detected_cp': detected_cp_selected,
                                      'actual_cp': actual_cp_selected,
                                      'log_size': log_size,
                                      'lag': lag,
                                      'lag_indices': lag_acc,
                                      'eval_focus': eval_foc,
                                      'TP': TP,
                                      'FP': FP,
                                      'FN_TP': FN_TP,
                                      'precision': precision,
                                      'recall': recall,
                                      'F1_score': f1_score}
                    evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],
                                                  ignore_index=True)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    evaluation_report_agg = evaluation_report_agg.reset_index()
    evaluation_report_agg_lag_5 = evaluation_report_agg[evaluation_report_agg['lag'] == 5]

    # Calculate the average of the 'weighted_F1' column
    evaluation_report_agg_lag_5_F1_avg = round(np.mean(evaluation_report_agg_lag_5.F1_score.values) * 100,2)

    if save:
        evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}.csv'), index=False)
        evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg.csv'),
                                     index=True)
        evaluation_report_agg_lag_5.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg_total_{evaluation_report_agg_lag_5_F1_avg}.csv'),
                                     index=True)
    return evaluation_report_agg


def evaluate_approach_steps_1_2(step, evaluation_lags, results=None, save: bool = True):
    print(f"Evaluation Step 2: change type detection accuracy")
    if step == 1:
        eval_focus = ['change_point']
    elif step == 2:
        eval_focus = ['sudden', 'gradual_start', 'gradual_end']
    elif step == 3:
        eval_focus = ['sudden', 'gradual', 'incremental', 'recurring']
    else:
        print("Invalid value. Exiting...")
        sys.exit()

    # load gold standard and detected drifts
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)
    if results is None:
        results = pd.read_csv(Path(dir_input, results_file_name))

    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)

    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)

        change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
        change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)

        for eval_foc in eval_focus:
            actual_cp_selected = [item[0] for item in change_points_and_types_actual if item[1] == eval_foc]
            detected_cp_selected = [item[0] for item in change_points_and_types_detected if item[1] == eval_foc]

            for lag in evaluation_lags:
                log_size = calc_log_size(results, eval_parameters['log_name'])
                lag_acc = int(log_size / 100 * lag)
                TP, FP = getTP_FP(detected_cp_selected, actual_cp_selected, lag_acc)
                FN_TP = len(actual_cp_selected)
                accuracy_dict = update_global_accuracy_dict(accuracy_dict, eval_foc, TP, FP, FN_TP)
                precision = get_precision(TP, FP)
                recall = get_recall(TP, FN_TP)
                f1_score = get_f1_score(precision, recall)

                evaluation_row = {'collection_name': eval_parameters['collection_name'],
                                  'log_name': eval_parameters['log_name'],
                                  'noise_level': eval_parameters['noise_level'],
                                  'complexity': eval_parameters['complexity'],
                                  'method': eval_parameters['method'],
                                  #'window_size': eval_parameters['window_size'],
                                  'detected_cp': detected_cp_selected,
                                  'actual_cp': actual_cp_selected,
                                  'log_size': log_size,
                                  'lag': lag,
                                  'lag_indices': lag_acc,
                                  'eval_focus': eval_foc,
                                  'TP': TP,
                                  'FP': FP,
                                  'FN_TP': FN_TP,
                                  'precision': precision,
                                  'recall': recall,
                                  'F1_score': f1_score}
                evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],
                                              ignore_index=True)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    weighted_F1_per_set = _get_weighted_F1_accuracy(evaluation_report)
    weighted_F1_per_set = weighted_F1_per_set[weighted_F1_per_set['lag'] == 5]
    weighted_F1_per_set_avg = round(np.mean(weighted_F1_per_set.Weighted_F1.values) * 100, 2)

    if save:
        evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}.csv'), index=False)
        evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg.csv'),
                                     index=True)
        weighted_F1_per_set.to_csv(
            Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg_total_{weighted_F1_per_set_avg}.csv'),
            index=True)
    return evaluation_report_agg


def evaluate_approach_steps_1_3(step, evaluation_lags, results=None, save: bool = True):
    print(f"Evaluation Step 3: drift type detection accuracy")
    if step == 1:
        eval_focus = ['change_point']
    elif step == 2:
        eval_focus = ['sudden', 'gradual_start', 'gradual_end']
    elif step == 3:
        eval_focus = ['sudden', 'gradual', 'incremental', 'recurring']
    else:
        print("Invalid value. Exiting...")
        sys.exit()
    # load gold standard and detected drifts
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)
    if results is None:
        results = pd.read_csv(Path(dir_input, results_file_name))

    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)
    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)
        change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
        change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)

        for eval_foc in eval_focus:
            actual_cp_selected = [item[0] for item in change_points_and_types_actual if item[2] == eval_foc]
            detected_cp_selected = [item[0] for item in change_points_and_types_detected if item[2] == eval_foc]

            for lag in evaluation_lags:
                log_size = calc_log_size(results, eval_parameters['log_name'])
                lag_acc = int(log_size / 100 * lag)
                TP, FP = getTP_FP(detected_cp_selected, actual_cp_selected, lag_acc)
                FN_TP = len(actual_cp_selected)
                accuracy_dict = update_global_accuracy_dict(accuracy_dict, eval_foc, TP, FP, FN_TP)
                precision = get_precision(TP, FP)
                recall = get_recall(TP, FN_TP)
                f1_score = get_f1_score(precision, recall)

                evaluation_row = {'collection_name': eval_parameters['collection_name'],
                                  'log_name': eval_parameters['log_name'],
                                  'noise_level': eval_parameters['noise_level'],
                                  'complexity': eval_parameters['complexity'],
                                  'method': eval_parameters['method'],
                                  #'window_size': eval_parameters['window_size'],
                                  'detected_cp': detected_cp_selected,
                                  'actual_cp': actual_cp_selected,
                                  'log_size': log_size,
                                  'lag': lag,
                                  'lag_indices': lag_acc,
                                  'eval_focus': eval_foc,
                                  'TP': TP,
                                  'FP': FP,
                                  'FN_TP': FN_TP,
                                  'precision': precision,
                                  'recall': recall,
                                  'F1_score': f1_score}
                evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],
                                              ignore_index=True)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    weighted_F1_per_set = _get_weighted_F1_accuracy(evaluation_report)
    weighted_F1_per_set = weighted_F1_per_set[weighted_F1_per_set['lag'] == 5]
    weighted_F1_per_set_avg = round(np.mean(weighted_F1_per_set.Weighted_F1.values) * 100, 2)

    if save:
        evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}.csv'), index=False)
        evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg.csv'),
                                     index=True)
        weighted_F1_per_set.to_csv(
            Path(dir_output, f'{results_file_name[:-4]}_evaluated_{step}_agg_total_{weighted_F1_per_set_avg}.csv'),
            index=True)
    return evaluation_report_agg


def main(step: int = 0, lags: List[int] = None, results=None, save=True):

    if step == 1:
        report = evaluate_approach_step_1(step, lags, results, save)
    elif step == 2:
        report = evaluate_approach_steps_1_2(step, lags, results, save)
    elif step == 3:
        report = evaluate_approach_steps_1_3(step, lags, results, save)
    elif step == 4:
        report = evaluate_approach_step_1_by_pattern(step, lags, results, option='change_severity')
    else:
        ValueError("Wrong argument in 'main_hyperparameter'")
        report = pd.DataFrame()

    # weighted_F1_per_set = _get_weighted_F1_accuracy(report)
    # weighted_F1_per_set_avg = np.mean(weighted_F1_per_set.Weighted_F1.values)
    #
    # file_naming = f'{results_file_name[:-4]}_evaluation_{step}_agg_{weighted_F1_per_set_avg}.csv'
    # file_name_agg = Path(dir_output, file_naming)
    # weighted_F1_per_set.to_csv(file_name_agg)

    return report


def get_actual_and_detected_change_types():
    gold_standard = util.create_and_save_gold_standard_from_drift_info(path_to_drift_info)

    actual_type_all, detected_type_all = [], []

    results = pd.read_csv(Path(dir_input, results_file_name))
    evaluation_report = pd.DataFrame()
    eval_configs = create_configuration_set(gold_standard, results)

    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)

        change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
        actual_type = [item[1] for item in change_points_and_types_actual]

        change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)
        detected_type = [item[1] for item in change_points_and_types_detected]

        actual_type_all.extend(actual_type)
        detected_type_all.extend((detected_type))

        f1 = f1_score(actual_type, detected_type, pos_label=3, average='weighted')
        precision = precision_score(actual_type, detected_type, average='weighted')
        recall = recall_score(actual_type, detected_type, average='weighted')
        #report = classification_report(actual_type, detected_type)
        #print(report)
        conf_matrix = confusion_matrix(actual_type, detected_type,  labels=['sudden', 'gradual_start', 'gradual_end'])

        true_false = [val1 == val2 for val1, val2 in zip(actual_type, detected_type)]
        false_count = true_false.count(False)

        #true_false = [False, False, True, True, True, False, False, True, True, False, False, False, False]

        sequence_lengths = []
        current_sequence = 0

        for value in true_false:
            if value == False:
                current_sequence += 1
            else:
                if current_sequence > 0:
                    sequence_lengths.append(current_sequence)
                    current_sequence = 0
        if current_sequence > 0:
            sequence_lengths.append(current_sequence)

        average_sequence_length_of_false = sum(sequence_lengths) / len(sequence_lengths) if sequence_lengths else 0


        evaluation_row = {'log_name': eval_parameters['log_name'],
                          'noise_level': eval_parameters['noise_level'],
                          'n_changes': len(actual_type),
                          'detected_type': detected_type,
                          'actual_type': actual_type,
                          'true_false': true_false,
                          'false_count': false_count,
                          'sequence_lengths': sequence_lengths,
                          'avg_seq_length_false': round(average_sequence_length_of_false, 1),
                          'F1_score': f1,
                          'precision': precision,
                          'recall': recall,
                          'conf_matrix': conf_matrix
                          }
        evaluation_freport = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],
                                      ignore_index=True)

    conf_matrix_global = confusion_matrix(actual_type_all, detected_type_all, labels=['sudden', 'gradual_start', 'gradual_end'])
    print(conf_matrix_global)
    print(classification_report(actual_type_all, detected_type_all, labels=['sudden', 'gradual_start', 'gradual_end']))
    evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_change_type_accuracy.csv'), index=False)

    return evaluation_report

if __name__ == '__main__':
    timing = package.classes_axillary.ExecutionTiming()

    evaluation_lags = [5] #[1, 5, 10]
    data_collections = ['datasets_evaluation']
    #approach_options = ['approach', 'approach_step_3', 'approach_steps_2_3']
    approach_options = ['step_1_by_pattern']
    file_names = [
        "results_adwin_j_datasets_evaluation_approach.csv",
        "results_bose_j_datasets_evaluation_approach.csv",
        "results_emd_datasets_evaluation_approach.csv",
        "results_lcdd_datasets_evaluation_approach.csv",
        "results_process_graphs_datasets_evaluation_approach.csv",
        "results_prodrift_datasets_evaluation_approach.csv",
        "results_zheng_datasets_evaluation_approach.csv"
    ]
    dir_input = Path('../output/reproduced')
    dir_output = Path('../output')
    #dir_input = Path('output')
    #dir_output = Path('output')

    for data_collection in data_collections:
        path_to_drift_info = Path('data_collection', data_collection, 'drift_info.csv')
        #path_to_drift_info = Path('evaluation_paper', 'data_collection', data_collection, 'drift_info.csv')

        for approach in approach_options:
            for results_file_name in file_names:
                print(f"WIP: data_collection: {data_collection}, approach {approach} ")
                #results_file_name = f'results_{data_collection}_{approach}.csv'
                #dir_output.mkdir(parents=True, exist_ok=True)
                results = pd.read_csv(f'{dir_input}/{results_file_name}')
                #results = pd.read_csv(f'{project_dir}/output/{results_file_name}')

                if approach.endswith('step_3'):
                    main(step=3, lags=evaluation_lags)
                elif approach.endswith('steps_2_3'):
                    main(step=2, lags=evaluation_lags)
                    main(step=3, lags=evaluation_lags)
                elif approach.endswith('step_1_by_pattern'):
                    main(step=4, lags=evaluation_lags)
                else:
                    main(step=1, lags=evaluation_lags, results=results)
                    main(step=2, lags=evaluation_lags, results=results)
                    main(step=3, lags=evaluation_lags, results=results)

                #get_actual_and_detected_change_types()
                #main_hyperparameter(step=1)
                #main_hyperparameter(step=2)
                #main_hyperparameter(step=3)

                timing.report_interim()

    timing.report_end()
    sys.exit()