# ----------------------------------------------
# Author: Alexander Kraus
# Date: 2023
# Description: This script adds noise to a data collection without noise, generated using CDLG tool.
# To test the robustness of our detection framework, we generated two variations of the base dataset
# by inserting noise into the event logs using this script. This script uses an existing noise-insertion technique
# that randomly inserts, removes, and swaps events in a fraction of the traces in an # event log,
# obtaining datasets with 20% (folder 'with_noise_5') and 40% (folder 'with_noise_10') noisy traces
# ----------------------------------------------


import sys, os
import package.classes_axillary
from package import utilities as util, noise_insertion
from pm4py import write_xes
from pathlib import Path
from pm4py.objects.log.obj import EventLog


def get_all_paths_to_event_logs(input_dir, file_endwith: str):
    all_paths = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith(file_endwith):
                all_paths.append(os.path.join(root, file))

    return all_paths


def folder_name_based_on_parameters(noise_par):
    output = 'none'
    if noise_par == (0.2, 0.2):
        output = 'with_noise_5'
    elif noise_par == (0.4, 0.2):
        output = 'with_noise_10'
    elif noise_par == (0.6, 0.2):
        output = 'with_noise_15'
    return output


def remove_empty_traces(event_log):
    log_new = EventLog()
    for trace in event_log:
        if len(trace) > 0:
            log_new.append(trace)

    return log_new


def main():
    noise_parameters = [(0.2, 0.2), (0.4, 0.2)]
    all_paths = get_all_paths_to_event_logs(input_dir=input_dir, file_endwith='.xes')

    for i, path_to_log in enumerate(all_paths):
        print(f"Case in progress: {len(all_paths)}/{i + 1}")
        event_log = util.load_event_log(path_to_log)
        log_name = os.path.basename(path_to_log)
        for noise_par in noise_parameters:
            noise_trace_prob, noisy_event_prob = noise_par
            event_log_with_noise = noise_insertion.insert_noise(event_log, noise_trace_prob, noisy_event_prob)
            event_log_with_noise_adj = remove_empty_traces(event_log_with_noise)
            output = folder_name_based_on_parameters(noise_par)
            Path(output_dir, output).mkdir(parents=True, exist_ok=True)
            out_dir = os.path.join(output_dir, output, log_name)
            write_xes(event_log_with_noise_adj, out_dir)

    return None


if __name__ == "__main__":
    timing = package.classes_axillary.ExecutionTiming()
    output_dir = Path("datasets_evaluation")
    input_dir = Path(output_dir, "without_noise")
    main()
    timing.report_end()
    sys.exit()
