import random
import sys
import subprocess
import os
import re
import pandas as pd
from pm4py.objects.log.importer.xes import importer as xes_importer
from pathlib import Path
from package.utilities import get_all_paths_to_event_logs
import signal
#from pywinauto.application import Application
#from pywinauto import Desktop

def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(path_to_log, variant=variant, parameters=parameters)
    return event_log


def extract_drift_info(string, path_to_log):

    log_name = Path(path_to_log).name
    noise_level = Path(path_to_log).parts[-2]
    collection = Path(path_to_log).parts[-3]

    drift_info_list = []

    pattern = r'\((\d+)\)\s(.*?)\sdrift detected at trace: (\d+) \((.*?)\) after reading \d+ traces\.'
    matches = re.findall(pattern, string)
    if matches:
        for match in matches:
            change_id = match[0] if match[0] else 'na'
            drift_type = match[1].lower() if match[1] else 'na'
            trace_index = match[2] if match[2] else 'na'
            timestamp_str = match[3] if match[3] else 'na'
            timestamp = pd.to_datetime(timestamp_str) if timestamp_str != 'na' else 'na'

            drift_info = {
                'folder_name': collection,
                'eval_noise_level': noise_level,
                'log_name': log_name,
                'change_id': change_id,
                'calc_change_type': drift_type,
                'calc_change_index': trace_index,
                'timestamp': timestamp
            }

            drift_info_list.append(drift_info)
    else:
        drift_info = {
            'folder_name': collection,
            'eval_noise_level': noise_level,
            'log_name': log_name,
            'change_id': 'na',
            'calc_change_type': 'na',
            'calc_change_index': 'na',
            'timestamp': 'na'
        }

        drift_info_list.append(drift_info)

    return drift_info_list



def apply_prodrift_2_5(config, df, path_to_log):
    path_to_log_string = path_to_log.replace("\\", "/")
    jar_path = "ProDrift2.5.jar"

    if config == 'sudden':
        arguments = ['-fp', f'{path_to_log_string}', '-ddm', 'runs']
    elif config == 'gradual':
        arguments = ['-fp', f'{path_to_log_string}', '-ddm', 'runs', '-gradual']
    else:
        step_size = config.split('_')[-1]
        arguments = ['-fp', f'{path_to_log_string}', '-ddm', 'runs', '-ws', step_size, '-gradual']

    command = ["java", "-jar", jar_path] + arguments

    process = subprocess.Popen(command,
                               stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    process.wait()

    # Read the console output
    output_bytes = process.stdout.read()
    output_string = output_bytes.decode()
    print(output_string)

    result = extract_drift_info(output_string, path_to_log)
    for i, result_case in enumerate(result):
        print(f"Info ({i+1})")
        #print(f"Detected info: {result_case}")
        for key, value in result_case.items():
            print(key, ': ', value)
        print()
        df = df.append(result_case, ignore_index=True)
    return df


if __name__ == '__main__':
    dir_input = Path("../../../input", 'set_A')
    dir_output = Path('../../../evaluation', 'baseline_prodrift', 'prodrift_java')
    os.makedirs(Path(dir_output, dir_input.parts[-1]), exist_ok=True)

    configs = ['sudden', 'gradual']#, 'gradual_400', 'gradual_100']
    #configs = ['gradual']

    df = pd.DataFrame()
    all_paths = get_all_paths_to_event_logs(dir_input, file_endwith='.xes')
    #all_paths = [path for path in all_paths if Path(path).parts[-1] == 'log_78_1692952551.xes']
    for config in configs:
        for i, path_to_log in enumerate(all_paths):
        #for i, path_to_log in enumerate(random.sample(all_paths,10)):
            print()
            print('*'*45)
            print(f"Case exists: {len(all_paths)}/{i + 1}: {path_to_log}, {config}")
            df = apply_prodrift_2_5(config, df, path_to_log)
            df.to_csv(Path(dir_output, f"run_maaradji_prodrift_{config}.csv"), index_label=True)
            print()


    sys.exit()

