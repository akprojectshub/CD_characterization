# ----------------------------------------------
# Author: Alexander Kraus
# Date: 2023
# Description: This script calculates diverse statistics about the data collection
# ----------------------------------------------

import os, sys
sys.path.append("/work/alexkrau/projects/concept-drift-characterization")

import numpy as np
import pandas as pd

from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py import get_event_attribute_values, get_variants

import package.classes_axillary
import package.utilities as util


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


def process_event_log(path_to_log, measures):
    event_log = load_event_log(path_to_log)
    avg_trace_length = get_average_trace_length(event_log)
    event_class_size = get_size_of_event_class(event_log)
    unique_traces = len(get_variants(event_log).keys())
    log_size = len(event_log)
    return [avg_trace_length, event_class_size, unique_traces, log_size, path_to_log]





def main(num_cores=None):
    measures = ['collection', 'noise_level', 'log_name', 'trace_length', 'event_class_size', 'unique_traces', 'log_size']
    result_dict = create_result_dict(measures)

    all_paths = util.get_all_paths_to_event_logs(input_dir=dir_input, file_endwith='.xes')

    # Define a partial function with fixed arguments
    partial_process_event_log = partial(process_event_log, measures=measures)

    # Determine the number of CPU cores to use
    if num_cores is None:
        num_cores = cpu_count()-2 

    with Pool(processes=num_cores) as pool:
        # Use tqdm for progress bar
        with tqdm(total=len(all_paths), desc="Processing Event Logs") as pbar:
            for result in pool.imap_unordered(partial_process_event_log, all_paths):
                avg_trace_length, event_class_size, unique_traces, log_size, path_to_log = result
                result_dict = update_result_dict(result_dict, avg_trace_length, event_class_size, unique_traces, log_size, path_to_log)
                pbar.update(1)

    result_df = pd.DataFrame(result_dict)
    result_dict_summary = calc_total_averages(result_dict)
#    result_df = result_df.append(result_dict_summary, ignore_index=True)
    result_df = pd.concat([result_df, pd.DataFrame([result_dict_summary])], ignore_index=True)
    result_df.to_csv(os.path.join(dir_output,
                                  f'data_collection_analysis.csv'), index=True)

    return None


if __name__ == '__main__':
    dir_input = os.path.join('/work/alexkrau/projects/scdd/data/input/train')
    dir_output = os.path.join('/work/alexkrau/projects/scdd/data/input/train')
    #dir_output = os.path.join('evaluation')
    timing = package.classes_axillary.ExecutionTiming()
    main(num_cores=80)
    timing.report_end()
    sys.exit()
