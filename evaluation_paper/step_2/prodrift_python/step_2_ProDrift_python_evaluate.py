import os, sys

import package.classes_axillary
from package.classes_axillary import ChangeMomentsInputFile
import pandas as pd
from cdrift.evaluation import getTP_FP
import numpy as np
import itertools
from package import utilities as util
from pathlib import Path
import ast

def create_eval_parameters(eval_config, results):
    log_name, complexity, noise_level = eval_config

    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)
    #collection_name = results[results.log_name == log_name].collection_name.values[0]

    if not results[condition].empty and not results[results.log_name == log_name].empty:

        #opt_method = results[condition].config_opt_method.values[0]

        eval_parameters = {'log_name': log_name,
                           'complexity': complexity,
                           'noise_level': noise_level,
                           'method': 'java_tool',
                           'window_size': 'na',
                           #'opt_method': opt_method,
                           'collection_name': collection_name}
    else:
        eval_parameters = {'log_name': log_name,
                           'complexity': complexity,
                           'noise_level': noise_level,
                           'method': 'java_tool',
                           'window_size': 'na',
                           #'opt_method': opt_method,
                           'collection_name': collection_name}

    return eval_parameters

    # method = results[condition].config_method.values[0]
    # window_size = results[condition].config_window_size.values[0]
    # opt_method = results[condition].config_method.values[0]
    # collection_name = results[results.log_name == log_name].collection_name.values[0]
    #
    # eval_parameters = {'log_name': log_name,
    #                    'complexity': complexity,
    #                    'noise_level': noise_level,
    #                    'method': method,
    #                    'window_size': window_size,
    #                    'opt_method': opt_method,
    #                    'collection_name': collection_name}
    # return eval_parameters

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

def gold_standard_preprocessing(flat_file):

    # Extract the main data related to timestamps
    gold_standard_adjusted = flat_file.loc[(flat_file['drift_sub_attribute'].isin(['change_start', 'change_end']))]
    # Extract drift and change types
    drift_types = flat_file.loc[flat_file['drift_attribute'].isin(['drift_type'])]
    change_types = flat_file.loc[(flat_file['drift_sub_attribute'].isin(['change_type']))]
    change_index = flat_file.loc[(flat_file['drift_sub_attribute'].isin(['change_trace_index']))]

    # Add drift and change types tot the main data
    gold_standard_adjusted = pd.merge(gold_standard_adjusted,
                              drift_types[['log_name', 'drift_or_noise_id', 'value']],
                              on=['log_name', 'drift_or_noise_id'],
                              how='left')
    gold_standard_adjusted = pd.merge(gold_standard_adjusted,
                              change_types[['log_name', 'drift_or_noise_id', 'drift_attribute', 'value']],
                              on=['log_name', 'drift_or_noise_id', 'drift_attribute'],
                              how='left')

    gold_standard_adjusted.rename(columns={'value': ChangeMomentsInputFile.change_type.value,
                                   'value_y': ChangeMomentsInputFile.drift_type.value,
                                   'value_x': ChangeMomentsInputFile.timestamp.value}, inplace=True)

    gold_standard_adjusted = pd.merge(gold_standard_adjusted,
                              change_index[['log_name', 'drift_or_noise_id', 'drift_attribute', 'value']],
                              on=['log_name', 'drift_or_noise_id', 'drift_attribute'],
                              how='left')
    # Rename and reorder main data
    gold_standard_adjusted.rename(columns={'value': ChangeMomentsInputFile.change_index.value,
                                   'drift_or_noise_id': ChangeMomentsInputFile.drift_id.value,
                                   'drift_attribute': ChangeMomentsInputFile.change_id.value,
                                   'drift_sub_attribute': ChangeMomentsInputFile.change_start_end.value},
                          inplace=True)

    column_order = [ChangeMomentsInputFile.complexity.value,
                    ChangeMomentsInputFile.log_name.value,
                    ChangeMomentsInputFile.drift_id.value,
                    ChangeMomentsInputFile.drift_type.value,
                    ChangeMomentsInputFile.change_id.value,
                    ChangeMomentsInputFile.change_type.value,
                    ChangeMomentsInputFile.timestamp.value,
                    ChangeMomentsInputFile.change_index.value,
                    ChangeMomentsInputFile.change_start_end.value]

    gold_standard_adjusted = gold_standard_adjusted.reindex(column_order, axis=1)
    # Drop duplicates since sudden change types do not have and end timestamp
    gold_standard_adjusted.drop_duplicates(subset=column_order[:-2], inplace=True)

    gold_standard_adjusted.loc[(gold_standard_adjusted[ChangeMomentsInputFile.change_type.value] == 'gradual') &
                       (gold_standard_adjusted[
                            ChangeMomentsInputFile.change_start_end.value] == 'change_start'), ChangeMomentsInputFile.change_type.value] = 'gradual_start'
    gold_standard_adjusted.loc[(gold_standard_adjusted[ChangeMomentsInputFile.change_type.value] == 'gradual') &
                       (gold_standard_adjusted[
                            ChangeMomentsInputFile.change_start_end.value] == 'change_end'), ChangeMomentsInputFile.change_type.value] = 'gradual_end'

    return gold_standard_adjusted

def load_gold_standard(path_to_file):
    gold_standard = pd.read_csv(path_to_file)
    gold_standard_adjusted = gold_standard_preprocessing(gold_standard)
    return gold_standard_adjusted

def get_detected_change_point_and_type(results, eval_parameters):
    log_name = eval_parameters['log_name']
    noise_level = eval_parameters['noise_level']

    condition = (results.log_name == log_name) & (results.eval_noise_level == noise_level)

    if sum(condition) == 0:
        change_points_log_name = []
        change_types_log_name = []
    else:
        temp = results[condition].calc_change_index.tolist()
        if 'na' in temp:
            change_points_log_name = []
        else:
            change_points_log_name = [x if type(x) == int else eval(x) for x in temp]
        change_types_log_name = results[condition].calc_change_type.tolist()

    return list(zip(change_points_log_name, change_types_log_name))

def get_actual_change_point_and_type(gold_standard, eval_parameters):
    log_name = eval_parameters['log_name']

    # grouped_info = gold_standard.groupby(['log_name']).agg({'change_index': list,
    #                                                         'change_type': list,
    #                                                         'drift_type': list}).reset_index()
    # grouped_info_cp = extract_unique_sorted_integers(gold_standard, 'change_index')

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
    grouping = ['noise_level', 'lag', 'eval_focus']
    evaluation_report_agg = evaluation_report.groupby(grouping).agg(aggregations)

    evaluation_report_agg = evaluation_report_agg.assign(Precision=lambda x: get_precision(x['TP'], x['FP']))
    evaluation_report_agg = evaluation_report_agg.assign(Recall=lambda x: get_recall(x['TP'], x['FN_TP']))
    evaluation_report_agg = evaluation_report_agg.assign(F1_score=lambda x: get_f1_score(x['Precision'], x['Recall']))

    return evaluation_report_agg

def evaluate_prodrift_step_1(eval_focus, evaluation_lags):
    print(f"ProDrift evaluation: change point detection accuracy")

    #evaluation_report = pd.read_csv(Path(dir_output, f'{results_file_name[:-4]}_evaluated_change_point.csv'))
    #load gold standard and detected drifts
    #gold_standard = load_gold_standard(path_to_file=path_to_gold_standard)
    gold_standard = pd.read_csv(path_to_gold_standard)
    results = pd.read_csv(Path(dir_input, file_name_with_results))

    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)


    failed_evaluations = []
    for i, eval_config in enumerate(eval_configs):
        #try:
            print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
            eval_parameters = create_eval_parameters(eval_config, results)
            change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
            change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)

            for eval_foc in eval_focus:

                actual_cp_selected = [item[0] for item in change_points_and_types_actual]
                detected_cp_selected = [item[0] for item in change_points_and_types_detected]
                for lag in evaluation_lags:
                    log_size = calc_log_size(gold_standard, eval_parameters['log_name'])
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
                               #'opt_method': eval_parameters['opt_method'],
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

    evaluation_report.to_csv(Path(dir_output, f'{file_name_with_results[:-4]}_evaluated_change_point.csv'), index=False)

    evaluation_report_agg = get_total_evaluation_results(evaluation_report)
    evaluation_report_agg.to_csv(Path(dir_output, f'{file_name_with_results[:-4]}_evaluated_change_point_agg.csv'), index=True)
        #except:
        #    print(f"Evaluation failed: {len(eval_configs)}/{i + 1}: {eval_config}")
        #    failed_evaluations.append(eval_config)

    print(f"Failed evaluation: {len(failed_evaluations)}")
    print(failed_evaluations)
    return None

def evaluate_prodrift_step_1_2(eval_focus, evaluation_lags):
    print(f"ProDrift evaluation: change type detection accuracy")

    #load gold standard and detected drifts
    #gold_standard = load_gold_standard(path_to_file=path_to_gold_standard)
    gold_standard = pd.read_csv(path_to_gold_standard)
    results = pd.read_csv(Path(dir_input, file_name_with_results))

    measures = ['TP', 'FP', 'FN_TP']
    accuracy_dict = create_global_accuracy_dict(eval_focus, measures)

    evaluation_report = pd.DataFrame()

    eval_configs = create_configuration_set(gold_standard, results)

    failed_evaluations = []
    for i, eval_config in enumerate(eval_configs):
        try:
            print(f"Evaluation in progress: {len(eval_configs)}/{i + 1}: {eval_config}")
            eval_parameters = create_eval_parameters(eval_config, results)
            change_points_and_types_actual = get_actual_change_point_and_type(gold_standard, eval_parameters)
            change_points_and_types_detected = get_detected_change_point_and_type(results, eval_parameters)

            for eval_foc in eval_focus:

                actual_cp_selected = [item[0] for item in change_points_and_types_actual if item[1] == eval_foc]
                detected_cp_selected = [item[0] for item in change_points_and_types_detected if item[1] == eval_foc]

                for lag in evaluation_lags:
                    log_size = calc_log_size(gold_standard, eval_parameters['log_name'])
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
                               #'opt_method': eval_parameters['opt_method'],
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

            evaluation_report.to_csv(Path(dir_output, f'{file_name_with_results[:-4]}_evaluated_change_type.csv'), index=False)

            evaluation_report_agg = get_total_evaluation_results(evaluation_report)
            evaluation_report_agg.to_csv(Path(dir_output, f'{file_name_with_results[:-4]}_evaluated_change_type_agg.csv'), index=True)
        except:
            print(f"Evaluation failed: {len(eval_configs)}/{i + 1}: {eval_config}")
            failed_evaluations.append(eval_config)

    print(f"Failed evaluation: {len(failed_evaluations)}")
    print(failed_evaluations)
    return None

def main():

    #evaluation_lags = [1, 5, 10]
    evaluation_lags = [5]
    evaluate_prodrift_step_1(['change_point'], evaluation_lags)
    evaluate_prodrift_step_1_2(['sudden', 'gradual_start', 'gradual_end'], evaluation_lags)

    return None

if __name__ == '__main__':
    timing = package.classes_axillary.ExecutionTiming()
    run = 'sudden'
    collection_name = 'set_A'
    path_to_gold_standard = Path("../../../input", collection_name, 'gold_standard.csv')
    dir_input = Path('../../../evaluation', 'baseline_prodrift', 'prodrift_java')
    dir_output = Path('../../../evaluation', 'baseline_prodrift', 'prodrift_java')
    file_name_with_results = f'run_maaradji_prodrift_{run}.csv'

    main()
    timing.report_end()
    sys.exit()
