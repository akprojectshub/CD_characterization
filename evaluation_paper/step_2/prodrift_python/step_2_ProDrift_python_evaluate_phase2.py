import sys
import pandas as pd

import package.classes_axillary
from cdrift.evaluation import getTP_FP
import numpy as np
import itertools
from package import utilities as util
from pathlib import Path
import ast

def create_eval_parameters(eval_config, results):
    log_name, complexity, noise_level = eval_config

    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)
    collection_name = results[results.log_name == log_name].collection_name.values[0]

    if not results[condition].empty and not results[results.log_name == log_name].empty:

        method = results[condition].config_method.values[0]
        window_size = results[condition].config_window_size.values[0]

        eval_parameters = {'log_name': log_name,
                           'complexity': complexity,
                           'noise_level': noise_level,
                           'method': method,
                           'window_size': window_size,
                           'collection_name': collection_name}
    else:
        eval_parameters = {'log_name': log_name,
                           'complexity': complexity,
                           'noise_level': noise_level,
                           'method': 'na',
                           'window_size': 'na',
                           'collection_name': collection_name}

    return eval_parameters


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

    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)

    change_points_log_name = results[condition].calc_change_index.tolist()
    if 'na' in change_points_log_name or len(change_points_log_name) == 0:
        change_points_log_name = []
        change_types_log_name = []
        change_drift_log_name = []
    else:
        change_points_log_name = [x if type(x) == int else eval(x) for x in results[condition].calc_change_index.tolist()]
        change_types_log_name = results[condition].calc_change_type.tolist()
        change_drift_log_name = results[condition].calc_drift_type.tolist()

    return list(zip(change_points_log_name, change_types_log_name, change_drift_log_name))

def get_actual_change_point_and_type(gold_standard, eval_parameters):
    log_name = eval_parameters['log_name']

    change_points_log_name = ast.literal_eval(gold_standard[gold_standard.log_name == log_name].change_point.values[0])
    change_types_log_name = ast.literal_eval(gold_standard[gold_standard.log_name == log_name].change_type.values[0])
    change_drift_log_name = ast.literal_eval(gold_standard[gold_standard.log_name == log_name].drift_type.values[0])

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
    precision = np.where(TP + FP > 0, np.divide(TP, TP + FP),0)
    return precision

def get_recall(TP, FN_TP):
    recall = np.where(FN_TP > 0, np.divide(TP , FN_TP), 0)
    return recall

def get_f1_score(precision, recall):
    try:
        f1_score = (2*precision*recall)/(precision+recall)
        return f1_score
    except:
        print("Calculation of F1-Score resulted in division by 0.")
        f1_score = np.NaN

    return f1_score


def create_configuration_set(gold_standard, results):
    log_names = gold_standard.log_name.tolist()
    complexity = gold_standard.complexity.tolist()
    log_name_complexity = list(set(zip(log_names, complexity)))
    noise_levels = list(set(results.eval_noise_level.tolist()))
    eval_configs = list(itertools.product(log_name_complexity, noise_levels))
    eval_configs = [(*item[0], item[1]) for item in eval_configs]

    return eval_configs


def get_total_evaluation_results(evaluation_report):
    aggregations = {
        'TP': 'sum',
        'FP': 'sum',
        'FN_TP': 'sum'}
    #grouping = ['noise_level', 'complexity', 'method', 'window_size', 'lag', 'eval_focus']
    grouping = ['noise_level', 'lag',  'eval_focus']
    evaluation_report_agg = evaluation_report.groupby(grouping).agg(aggregations)

    evaluation_report_agg = evaluation_report_agg.assign(Precision=lambda x: get_precision(x['TP'], x['FP']))
    evaluation_report_agg = evaluation_report_agg.assign(Recall=lambda x: get_recall(x['TP'], x['FN_TP']))
    evaluation_report_agg = evaluation_report_agg.assign(F1_score=lambda x: get_f1_score(x['Precision'], x['Recall']))

    return evaluation_report_agg

def evaluate_prodrift_step_1(eval_focus, evaluation_lags):
    print(f"ProDrift evaluation: change point detection accuracy")

    gold_standard = pd.read_csv(path_to_gold_standard)
    results = pd.read_csv(Path(dir_input, results_file_name))

    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    evaluation_report = pd.DataFrame()
    eval_configs = create_configuration_set(gold_standard, results)

    failed_evaluations = []
    for i, eval_config in enumerate(eval_configs):
        print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
        eval_parameters = create_eval_parameters(eval_config, results)
        change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
        change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)
        for eval_foc in eval_focus:
            actual_cp_selected = [item[0] for item in change_points_and_types_actual]
            detected_cp_selected = [item[0] for item in change_points_and_types_detected]
            for lag in evaluation_lags:
                log_size = calc_log_size(results, eval_parameters['log_name'])
                lag_acc = int(log_size /100 * lag)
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
                           'window_size': eval_parameters['window_size'],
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
                           'f1_score': f1_score}
                evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],  ignore_index=True)

    evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_change_point.csv'), index=False)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_change_point_agg.csv'), index=True)

    print(f"Failed evaluation: {len(failed_evaluations)}")
    print(failed_evaluations)
    return None

def evaluate_prodrift_step_1_2(eval_focus, evaluation_lags):
    print(f"ProDrift evaluation: change type detection accuracy")

    #load gold standard and detected drifts
    gold_standard = pd.read_csv(path_to_gold_standard)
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
                    lag_acc = int(log_size /100 * lag)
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
                               'window_size': eval_parameters['window_size'],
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
                               'f1_score': f1_score}
                    evaluation_report = pd.concat([evaluation_report, pd.DataFrame.from_records([evaluation_row])],  ignore_index=True)

    evaluation_report.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_change_type.csv'), index=False)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    evaluation_report_agg.to_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_change_type_agg.csv'), index=True)

    return None

def main():

    evaluation_lags = [1, 5, 10]
    #evaluate_prodrift_step_1(['change_point'], evaluation_lags)
    evaluate_prodrift_step_1_2(['sudden', 'gradual_start', 'gradual_end'], evaluation_lags)

    return None

if __name__ == '__main__':
    timing = package.classes_axillary.ExecutionTiming()
    path_to_gold_standard = Path("../../../input", 'set_A', 'gold_standard.csv')
    dir_input = Path('../../../evaluation', 'approach', 'prodrift')
    dir_output = Path('../../../evaluation', 'approach', 'prodrift')
    #results_file_name = f'results_prodrift_python_step_2_only.csv'
    results_file_name = f'results_prodrift_python_steps_1_2.csv'
    main()
    timing.report_end()
    sys.exit()
