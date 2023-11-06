# ----------------------------------------------
# Author: Alexander Kraus
# Date: 2023
# Description: This script calculates diverse statistics about the data collection
# ----------------------------------------------

import os, sys

import numpy as np
import package.classes_axillary
from package import utilities as util
from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py import get_event_attribute_values, get_variants
import pandas as pd


def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(path_to_log, variant=variant, parameters=parameters)
    return event_log


def get_all_paths_to_event_logs(input_dir, folder_startwith: str, file_endwith: str):
    all_paths = []
    for folder_name in os.listdir(input_dir):
        if folder_name.startswith(folder_startwith):
            evaluation_input_dir = os.path.join(input_dir, folder_name)
            for file_name in os.listdir(evaluation_input_dir):
                if file_name.endswith(file_endwith):
                    path_to_log = os.path.join(evaluation_input_dir, file_name)
                    all_paths.append(path_to_log)

    return all_paths


def get_average_trace_length(event_log):
    average_trace_lengths = []
    for trace in event_log:
        average_trace_lengths.append(len(trace))

    return sum(average_trace_lengths) / len(average_trace_lengths)

def get_size_of_event_class(event_log):
    activities = get_event_attribute_values(event_log, "concept:name")
    return len(set(activities))


def create_result_dict(measure):

    result_dict = {}

    for key in measure:
        result_dict[key] = []

    return result_dict

def calc_total_averages(result_dict):
    #result_dict_summary = deepcopy(result_dict)
    result_dict_summary = {}
    result_dict_summary['trace_length'] = np.average(result_dict['trace_length'])
    result_dict_summary['event_class_size'] = np.average(result_dict['event_class_size'])
    result_dict_summary['unique_traces'] = np.average(result_dict['unique_traces'])
    result_dict_summary['log_size'] = np.average(result_dict['log_size'])

    return result_dict_summary


def update_result_dict(result_dict, avg_trace_length, event_class_size, unique_traces, avg_log_size, path_to_log):
    collection = path_to_log.split(os.sep)[-3]
    noise_level = path_to_log.split(os.sep)[-2]
    log_name = path_to_log.split(os.sep)[-1]

    result_dict['collection'].append(collection)
    result_dict['noise_level'].append(noise_level)
    result_dict['log_name'].append(log_name)
    result_dict['trace_length'].append(avg_trace_length)
    result_dict['event_class_size'].append(event_class_size)
    result_dict['unique_traces'].append(unique_traces)
    result_dict['log_size'].append(avg_log_size)

    return result_dict


def main():
    measures = ['collection',
                'noise_level',
                'log_name',
                'trace_length',
                'event_class_size',
                'unique_traces',
                'log_size']

    result_dict = create_result_dict(measures)

    all_paths = util.get_all_paths_to_event_logs(input_dir=dir_input ,file_endwith='.xes')
    for i, path_to_log in enumerate(all_paths):
        print(f"Case in progress: {len(all_paths)}/{i + 1}: {path_to_log}")
        event_log = load_event_log(path_to_log)
        avg_trace_length = get_average_trace_length(event_log)
        event_class_size = get_size_of_event_class(event_log)
        unique_traces = len(get_variants(event_log).keys())
        log_size = len(event_log)
        result_dict = update_result_dict(result_dict, avg_trace_length, event_class_size, unique_traces, log_size, path_to_log)

    result_df = pd.DataFrame(result_dict)
    result_dict_summary = calc_total_averages(result_dict)
    result_df = result_df.append(result_dict_summary, ignore_index=True)
    result_df.to_csv(os.path.join(dir_output,
                                  f'data_collection_analysis.csv'), index=True)

    return None


if __name__ == '__main__':
    dir_input = os.path.join('', 'set_A', 'without_noise')
    dir_output = os.path.join('', 'set_A')
    #dir_output = os.path.join('evaluation')
    timing = package.classes_axillary.ExecutionTiming()
    main()
    timing.report_end()
    sys.exit()
