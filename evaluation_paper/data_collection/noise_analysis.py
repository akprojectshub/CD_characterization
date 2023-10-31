import os
import sys
import pandas as pd
import random
import pickle
import math
from datetime import datetime

import package.utilities as util
from package import configurations as config
from pm4py.objects.log.importer.xes import importer as xes_importer
from package.approach import insert_noise
from copy import deepcopy
from collections import defaultdict, Counter
from package.axillary_classes import ColumnNames, ChangeMomentsInputFile, EventAttributeNames, ResultsData, ChangeType
from tqdm import tqdm
from sklearn.metrics import jaccard_score
import Levenshtein
import seaborn as sns
import matplotlib.pyplot as plt
from pm4py import write_xes
from multiprocessing import Pool, RLock, freeze_support, cpu_count
import itertools
from package.utilities import get_all_paths_to_event_logs
from pathlib import Path
from timeit import default_timer

def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(
        os.path.join(path_to_log),
        variant=variant,
        parameters=parameters)

    return event_log


def calc_dfg_from_event_log(event_log):
    beh_repr = []

    for trace_id, trace in tqdm(enumerate(event_log), desc='Behavioral representation calc in progress'):
        for event_id, event in enumerate(trace):
            if event_id == 0:
                directly_follows = (EventAttributeNames.start_event.value,
                                    trace[event_id][EventAttributeNames.concept_name.value])
            elif event_id + 1 == len(trace):
                directly_follows = (trace[event_id][EventAttributeNames.concept_name.value],
                                    EventAttributeNames.end_event_name.value)
            else:
                directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
                                    trace[event_id][EventAttributeNames.concept_name.value])

            beh_repr.append(directly_follows)

    beh_repr = Counter(beh_repr)
    beh_rep_df = pd.DataFrame.from_dict(beh_repr, orient='index')
    beh_rep_df.columns=['0']

    beh_rep_df.fillna(0, inplace=True)

    return beh_rep_df


def calculate_changes_needed(tuple1, tuple2):
    len1 = len(tuple1)
    len2 = len(tuple2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        dp[i][0] = i

    for j in range(len2 + 1):
        dp[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if tuple1[i - 1] == tuple2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i][j - 1], dp[i - 1][j])
    max_distance = max(len1, len2)
    normalized_distance = dp[len1][len2] / max_distance

    return normalized_distance


def calculate_similarity_levenshtein(log1, log2):

    similarities = []
    for i, trace1 in enumerate(log1):
        trace1_seq = tuple([event.get("concept:name") for event in trace1])
        trace2_seq = tuple([event.get("concept:name") for event in log2[i]])
        sim = calculate_changes_needed(trace1_seq, trace2_seq)
        similarities.append(1 - sim)

    return sum(similarities) / len(similarities)


def calculate_similarity(log1, log2):
    similarities = []
    for i, trace1 in enumerate(log1):
        score = 0
        trace1_seq = [event.get("concept:name") for event in trace1]
        trace2_seq = [event.get("concept:name") for event in log2[i]]
        for j, event in enumerate(trace1_seq):
            try:
                if event == trace2_seq[j]:
                    score += 1
            except:
                pass
        similarities.append(score / len(trace1_seq))

    return sum(similarities) / len(similarities)



def plot_heatmap(similarities_df, log_name, evaluation_out_dir):
    plt.figure(figsize=(8, 6))
    sns.heatmap(similarities_df, annot=True, cmap='coolwarm', linewidths=0.5)

    # Customize the plot
    plt.title(f'Similarity to log without noise {log_name}')
    plt.xlabel('Event noise level')
    plt.ylabel('Trace noise level')

    # Display the plot

    plt.savefig(f"{evaluation_out_dir}/Noise_impact_{log_name[:-4]}.png")

    #plt.show()

    return None


def calculate_similarity_dfg(log1, log2):

    print()
    dfg1_df = calc_dfg_from_event_log(log1)
    dfg2_df = calc_dfg_from_event_log(log2)
    merged_df = pd.merge(dfg1_df, dfg2_df, how='outer', left_index=True, right_index=True)
    merged_df = merged_df.fillna(0)

    #sim_df = util.calculate_cosine_similarity(merged_df)
    #sim_df = util.calculate_euclidean_similarity_norm_based(merged_df)
    sim_df = util.calculate_jaccard_similarity(merged_df)
    return sim_df.iloc[0, -1]


def main_full():
    evaluation_out_dir = os.path.join("../../evaluation", 'noise_impact_analysis')

    noise_levels_trace = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    noise_levels_event = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    similarities_df_all = pd.DataFrame()
    evaluation_input_dir = os.path.join(config.DEFAULT_INPUT_DIR, 'experiments_all_types_v3_1684230649')
    log_list = [file for file in os.listdir(evaluation_input_dir) if file.endswith('.xes')]
    random.shuffle(log_list)
    #selected_logs = log_list[:50]
    for log_name in tqdm(log_list):
        print("\n", '=' * 80, "\n")
        print(f"Log in progress: {log_name}")
        similarities_df = pd.DataFrame(columns=[str(v) for v in noise_levels_event])
        path_to_log = os.path.join(evaluation_input_dir, log_name)
        event_log = load_event_log(path_to_log)
        for noise_trace in noise_levels_trace:
            print(f"Trace noise parameter in progress: {noise_trace}")
            row_sim_position = []
            for noise_event in noise_levels_event:
                log_with_noise = insert_noise(deepcopy(event_log), noise_trace, noise_event)
                #sim_position = calculate_similarity(event_log, log_with_noise)
                sim_position = calculate_similarity_levenshtein(event_log, log_with_noise)
                row_sim_position.append(sim_position)

            similarities_df.loc[len(similarities_df)] = row_sim_position

        similarities_df['trace_noise'] = [log_name + '_pos_' + str(v) for v in noise_levels_trace]
        similarities_df.set_index('trace_noise', inplace=True)

        plot_heatmap(similarities_df, log_name, evaluation_out_dir)

        similarities_df_all = pd.concat([similarities_df_all, similarities_df], ignore_index=False)

        similarities_df_all.to_csv(f'{evaluation_out_dir}/noise_similarity_levenshtein_full.csv', index=True)

    return None


def main_short():
    evaluation_out_dir = os.path.join("../../evaluation", 'noise_impact_analysis')


    #noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    noise_levels_trace = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    noise_levels_event = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    similarities_df_all = pd.DataFrame()
    evaluation_input_dir = os.path.join(config.DEFAULT_INPUT_DIR, 'experiments_all_types_v3_1684230649')
    for log_name in tqdm(os.listdir(evaluation_input_dir)):
        if log_name.endswith('.xes'):
            print("\n", '=' * 80, "\n")
            print(f"Log in progress: {log_name}")
            similarities_df = pd.DataFrame(columns=[str(v) for v in noise_levels_event])
            path_to_log = os.path.join(evaluation_input_dir, log_name)
            event_log = load_event_log(path_to_log)
            for noise_trace in noise_levels_trace:
                print(f"Trace noise parameter in progress: {noise_trace}")
                row_sim_position = []

                # TODO: remove the row below and uncomment the rows after
                log_with_noise = insert_noise(deepcopy(event_log), noise_trace, noise_trace)
                #sim_position = calculate_similarity(event_log, log_with_noise)
                sim_position = calculate_similarity_levenshtein(event_log, log_with_noise)
                row_sim_position.append(sim_position)
                similarities_df.loc[len(similarities_df)] = row_sim_position * len(similarities_df.columns)

                #for noise_event in noise_levels_event:
                #    log_with_noise = insert_noise(deepcopy(event_log), noise_trace, noise_event)
                #    #sim_position = calculate_similarity(event_log, log_with_noise)
                #    sim_position = calculate_similarity(log_with_noise, event_log)
                #    row_sim_position.append(sim_position)

                # similarities_df.loc[len(similarities_df)] = row_sim_position

            similarities_df['trace_noise'] = [log_name + '_pos_' + str(v) for v in noise_levels_trace]
            similarities_df.set_index('trace_noise', inplace=True)

            plot_heatmap(similarities_df, log_name, evaluation_out_dir)

            similarities_df_all = pd.concat([similarities_df_all, similarities_df], ignore_index=False)

        similarities_df_all.to_csv(f'{evaluation_out_dir}/noise_similarity_levenshtein_short.csv', index=True)

    return None

def get_all_noise_settings(par_list: list = None):

    if par_list is None:
        par_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    settings = list(itertools.product(par_list, par_list))

    return settings




def load_pickle_object(path_to_log, trace_noise, event_noise):
    log_name = os.path.basename(path_to_log)
    noise_level = 't' + str(trace_noise).split('.')[-1] + '_e' + str(event_noise).split('.')[-1]

    file_name = f"{log_name[:-4]}_gold_standard_{noise_level}"
    file = open(f"data/{file_name}.pickle", 'rb')
    data = pickle.load(file)

    return data


def define_export_path(path_to_log, trace_noise):
    collection_name = path_to_log.split(os.sep)[-2]
    log_name = os.path.basename(path_to_log)
    if trace_noise == 0.0:
        subfolder = 'without_noise'
    elif trace_noise == 0.4:
        subfolder = 'with_noise_10'
    elif trace_noise == 0.8:
        subfolder = 'with_noise_20'
    else:
        subfolder = 'similar'

    output_path = os.path.join('../../input', 'synthetic_logs', subfolder, collection_name)
    os.makedirs(output_path, exist_ok=True)
    output_path = os.path.join('../../input', 'synthetic_logs', subfolder, collection_name, log_name)
    return output_path


def extract_event_logs_with_noise_from_pickles():
    trace_noises = [0.4, 0.8]
    all_paths = get_all_paths_to_event_logs(input_dir=dir_input, folder_startwith='experiments_CDD',file_endwith='.xes')
    for i, path_to_log in enumerate(all_paths):
        print(f"Case in progress: {len(all_paths)}/{i + 1}: {path_to_log}")

        for trace_noise in trace_noises:
            data = load_pickle_object(path_to_log, trace_noise=trace_noise, event_noise=0.8)
            noisy_event_log = data.event_log
            output_path = define_export_path(path_to_log, trace_noise)
            write_xes(noisy_event_log, output_path)

    return None


def callFunction(arg):
    """Wrapper for testing functions, as for the multiprocessing pool, one can only use one function, not multiple

    Args:
        idx (int): Position-Index for the progress bar of the evaluation
        vals (Tuple[str,List]): Tuple of name of the approach, and its parameter values
    """
    path_to_log, noise_trace, noise_event = arg
    arg_dict = {'path_to_log': path_to_log,
                'noise_trace': noise_trace,
                'noise_event': noise_event}
    return globals()['sim_calc'](**arg_dict)


def sim_check(path_to_collection_1, path_to_collection_2):
    event_log_1 = load_event_log(path_to_collection_1)
    event_log_2 = load_event_log(path_to_collection_2)
    similarity = calculate_similarity_levenshtein(event_log_1, event_log_2)

    return similarity


def check_logwise_sim_between_collection(path_to_collection_1, path_to_collection_2):
    results = defaultdict(list)
    paths_collection_1 = get_all_paths_to_event_logs(path_to_collection_1)
    paths_collection_2 = get_all_paths_to_event_logs(path_to_collection_2)
    for path in paths_collection_1:
        log_name = Path(path).parts[-1]
        path2 = [item for item in paths_collection_2 if Path(item).parts[-1] == log_name][0]
        similarity = sim_check(path, path2)
        results['log_name'].append(log_name)
        results['similarity'].append(similarity)

    results_df = pd.DataFrame.from_dict(results)
    mean_values = results_df.mean()
    results_df = results_df.append(mean_values, ignore_index=True)

    Path(dir_output).mkdir(parents=True, exist_ok=True)
    file_name ='similarity_' + Path(path_to_collection_1).parts[-1] + '_vs_'+ Path(path_to_collection_2).parts[-1] + '.csv'
    results_df.to_csv(Path(dir_output, file_name), index=False)

    return results


def sim_calc(path_to_log, noise_trace, noise_event):
    print(path_to_log, noise_trace, noise_event)
    event_log = load_event_log(path_to_log)
    log_with_noise = insert_noise(deepcopy(event_log), noise_trace, noise_event)
    sim_position = calculate_similarity_levenshtein(event_log, log_with_noise)
    path_obj = Path(path_to_log)
    return [sim_position, path_obj.name, noise_trace, noise_event]

def main(num_cores:int = None):
    if num_cores is None:
        num_cores = cpu_count() - 2

    par_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    settings = list(itertools.product(par_list, par_list))
    paths = get_all_paths_to_event_logs(input_dir=dir_input, file_endwith='.xes')

    arguments = list(itertools.product(paths, settings))
    arguments = [(item[0], *item[1]) for item in arguments]

    Path(dir_output).mkdir(parents=True, exist_ok=True)

    ## Run all experiments using multiprocessing ##
    time_start = default_timer()
    freeze_support()  # for Windows support
    tqdm.set_lock(RLock())  # for managing output contention
    results = []
    with Pool(num_cores, initializer=tqdm.set_lock, initargs=(tqdm.get_lock(),)) as p:
        for result in tqdm(p.imap(callFunction, arguments),
                           desc="Calculating.. Completed PCD Instances",
                           total=len(arguments)):
            results.append(result)

    elapsed_time = math.floor(default_timer() - time_start)
    # Write instead of print because of progress bars (although it shouldnt be a problem because they are all done)
    elapsed_formatted = datetime.strftime(datetime.utcfromtimestamp(elapsed_time), '%H:%M:%S')
    tqdm.write(f"The execution took {elapsed_formatted}")


    #flattened_results = [res for function_return in results for res in function_return]
    df = pd.DataFrame(results, columns=['similarity', 'log', 'trace_noise', 'event_noise'])
    df.to_csv(f"{dir_output}/noise_impact_analysis.csv", index=False)

    return None




if __name__ == '__main__':
    dir_input = Path('../../input', 'set_A', 'without_noise')
    dir_input_2 = Path('../../input', 'set_A', 'with_noise_5')
    dir_input_3 = Path('../../input', 'set_A', 'with_noise_10')
    dir_output = os.path.join('../../evaluation', 'noise_analysis')
    timing = util.ExecutionTiming()
    #extract_event_logs_with_noise_from_pickles()
    #main_full()

    #check_logwise_sim_between_collection(dir_input, dir_input_2)
    #check_logwise_sim_between_collection(dir_input, dir_input_3)
    #check_logwise_sim_between_collection(dir_input_2, dir_input_3)

    main()
    timing.report_end()
    sys.exit()
