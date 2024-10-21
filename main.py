import sys
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, RLock, freeze_support, cpu_count
import itertools
import pandas as pd

from package.detection_change_points import change_point_detection_load
from package.classes_axillary import ExecutionTiming
from package.preprocessing import load_event_log, preprocessing_calculation
from package.detection_change_points import change_point_detection
from package.detection_change_types import detection_process_changes
from package.detection_drift_types import step_3_drift_detection
from package.utilities import get_all_paths_to_event_logs
from package.classes_concept_drift import ChangePoint, ProcessChange, Drift
from package import configurations as config

def report_template(parameters):
    template_record = {
        'collection_name': parameters['collection_name'],
        'eval_noise_level': parameters['noise_level'],
        'eval_complexity': parameters['complexity'],
        'log_size': parameters['log_size'],
        'log_name': parameters['log_name'],
        'calc_drift_id': 'na',
        'calc_process_change_id': 'na',
        'calc_change_id': 'na',
        'calc_change_index': 'na',
        'calc_change_moment': 'na',
        'calc_change_type': 'na',
        'calc_drift_type': 'na',
        'config_method': parameters['method'],
        # 'config_window_size': parameters['window_size'],
        'config_constant_alpha': config.CONSTANT_ALPHA,
        'config_similarity': config.SIMILARITY,
        'config_incremental': config.INCREMENTAL_DRIFT_PAR,
        'config_recurring': config.RECURRING_DRIFT_PAR,
        'config_steps': parameters['approach_steps']
    }
    return template_record


def create_report(parameters, drift_collection, all_change_points):
    template_record = report_template(parameters)
    records = []
    if not drift_collection:
        records.append(template_record)
    else:
        for change_point_init in all_change_points:
            found = False
            for drift in drift_collection:
                for process_change in drift.drift_process_changes:
                    if process_change.id != 0 and not found:
                        change_points_found = [process_change.change_start, process_change.change_end]
                        for change_point_found in change_points_found:
                            if change_point_found.id == change_point_init.id:
                                record = template_record.copy()
                                record.update({
                                    'calc_drift_id': drift.id,
                                    'calc_process_change_id': process_change.id,
                                    'calc_change_id': change_point_found.id,
                                    'calc_change_index': change_point_found.trace_id,
                                    'calc_change_moment': change_point_found.timestamp,
                                    'calc_change_type': change_point_found.type,
                                    'calc_drift_type': drift.drift_type,
                                })
                                records.append(record)
                                found = True
                                break

    result = pd.DataFrame(records)
    return result


def approach_step_3(path_to_log, parameters):

    # Set framework configurations
    config.RECURRING_DRIFT_PAR = parameters['recurring']
    config.INCREMENTAL_DRIFT_PAR = parameters['incremental']
    config.CONSTANT_ALPHA = parameters['alpha']

    # Load event log and set corresponding parameters
    event_log = load_event_log(path_to_log)
    parameters['log_size'] = len(event_log)
    parameters['path_to_log'] = path_to_log

    # Framework step 1: detect change points
    change_points_and_types_actual = change_point_detection_load(parameters['path_to_log'])
    change_index = [item[0] for item in change_points_and_types_actual]

    if len(change_index) == 0:
        result = create_report(parameters, drift_collection=[], all_change_points=[])
    else:
        # Framework preprocessing
        Precalculations = preprocessing_calculation(event_log, change_index)
        # Framework step 2: detect process changes
        change_points_and_types_actual = change_point_detection_load(parameters['path_to_log'])
        change_type = [item[1] for item in change_points_and_types_actual]
        all_change_points, all_process_changes = detection_process_changes(Precalculations, change_type)
        # Framework step 3: detect concept drifts
        drift_collection = step_3_drift_detection(Precalculations, all_change_points, all_process_changes)
        result = create_report(parameters, drift_collection, all_change_points)

    ChangePoint.last_assigned_id = 0
    ProcessChange.last_assigned_id = 0
    Drift.last_assigned_id = 0

    return result


def approach_steps_2_3(path_to_log, parameters):

    # Set framework configurations
    config.RECURRING_DRIFT_PAR = parameters['recurring']
    config.INCREMENTAL_DRIFT_PAR = parameters['incremental']
    config.CONSTANT_ALPHA = parameters['alpha']

    # Load event log and set corresponding parameters
    event_log = load_event_log(path_to_log)
    parameters['log_size'] = len(event_log)
    parameters['path_to_log'] = path_to_log

    # Framework step 1: detect change points
    change_points_and_types_actual = change_point_detection_load(parameters['path_to_log'])
    change_index = [item[0] for item in change_points_and_types_actual]

    if len(change_index) == 0:
        result = create_report(parameters, drift_collection=[], all_change_points=[])
    else:
        # Framework preprocessing
        Precalculations = preprocessing_calculation(event_log, change_index)
        # Framework step 2: detect process changes
        all_change_points, all_process_changes = detection_process_changes(Precalculations)
        # Framework step 3: detect concept drifts
        drift_collection = step_3_drift_detection(Precalculations, all_change_points, all_process_changes)
        result = create_report(parameters, drift_collection, all_change_points)

    ChangePoint.last_assigned_id = 0
    ProcessChange.last_assigned_id = 0
    Drift.last_assigned_id = 0

    return result



def approach(path_to_log, parameters):

    # Set framework configurations
    config.RECURRING_DRIFT_PAR = parameters['recurring']
    config.INCREMENTAL_DRIFT_PAR = parameters['incremental']
    config.CONSTANT_ALPHA = parameters['alpha']

    # Load event log and set corresponding parameters
    event_log = load_event_log(path_to_log)
    parameters['log_size'] = len(event_log)
    parameters['path_to_log'] = path_to_log

    # Framework step 1: detect change points
    change_index = change_point_detection(event_log, parameters=parameters)

    if len(change_index) == 0:
        result = create_report(parameters, drift_collection=[], all_change_points=[])
    else:
        # Framework preprocessing
        Precalculations = preprocessing_calculation(event_log, change_index)
        # Framework step 2: detect process changes
        all_change_points, all_process_changes = detection_process_changes(Precalculations)
        # Framework step 3: detect concept drifts
        drift_collection = step_3_drift_detection(Precalculations, all_change_points, all_process_changes)
        result = create_report(parameters, drift_collection, all_change_points)

    ChangePoint.last_assigned_id = 0
    ProcessChange.last_assigned_id = 0
    Drift.last_assigned_id = 0

    return result


def callFunction(arg):
    path_to_log, incremental, recurring, alpha, approach = arg

    arg_dict = {'incremental': incremental,
                'recurring': recurring,
                'alpha': alpha,
                'method': config.STEP1['method'],
                'log_name': Path(path_to_log).name,
                'noise_level': Path(path_to_log).parent.name,
                'collection_name': Path(path_to_log).parent.parent.name,
                'complexity': 'na',
                'approach_steps': approach}

    return globals()[approach](path_to_log, arg_dict)


def create_arguments(paths, approach):
    arguments = [config.INCREMENTAL_DRIFT_PAR if isinstance(config.INCREMENTAL_DRIFT_PAR, list) else [
        config.INCREMENTAL_DRIFT_PAR],
                 config.RECURRING_DRIFT_PAR if isinstance(config.RECURRING_DRIFT_PAR, list) else [
                     config.RECURRING_DRIFT_PAR],
                 config.CONSTANT_ALPHA if isinstance(config.CONSTANT_ALPHA, list) else [config.CONSTANT_ALPHA],
                 [approach]]

    argument_combinations = list(itertools.product(paths, *arguments))

    return argument_combinations


def main_multiprocess(num_cores: int = None, approach: str = 'approach'):
    if num_cores is None:
        num_cores = cpu_count() - 2

    # Create arguments for the evaluation function
    paths = get_all_paths_to_event_logs(input_dir=config.DEFAULT_INPUT_DIR, file_endwith='.xes')
    arguments = create_arguments(paths, approach)

    all_step_1_approaches = ['emd', 'prodrift', 'zheng', 'bose_j', 'process_graphs', 'lcdd', 'adwin_j']
    for step_1_approach in all_step_1_approaches:
        config.STEP1['method'] = step_1_approach
        # Set output file name/path and create the directory
        output_file_name = f"results_{config.STEP1['method']}_{config.DEFAULT_INPUT_DIR.parts[-1]}_{approach}.csv"
        config.DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = Path(config.DEFAULT_OUTPUT_DIR, output_file_name)

        # Multiprocessing
        freeze_support()  # for windows support
        tqdm.set_lock(RLock())  # for managing output contention
        results = pd.DataFrame()

        with Pool(num_cores, initializer=tqdm.set_lock, initargs=(tqdm.get_lock(),)) as p:
            count_temp = 0
            for result in tqdm(p.imap(callFunction, arguments),
                               desc="Calculation in progress...",
                               total=len(arguments)):
                results = pd.concat([results, result], ignore_index=True)
                count_temp += 1
                if count_temp % 100 == 0:
                    results.to_csv(output_path, index=False)

        results.to_csv(output_path, index=False)

    return None



if __name__ == "__main__":
    timing = ExecutionTiming()
    # Default execution
    main_multiprocess(approach='approach')

    # Evaluation
    #main_multiprocess(approach='approach_step_3')
    #main_multiprocess(approach='approach_steps_2_3')
    timing.report_end()
    sys.exit()
