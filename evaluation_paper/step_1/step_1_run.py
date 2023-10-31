import os, sys
import pandas as pd
from package.utilities import get_eval_parameter, load_event_log, get_all_paths_to_event_logs, create_report
from cdrift.approaches import maaradji, zheng, bose, martjushev, process_graph_metrics, earthmover, lcdd
from package.utilities import ExecutionTiming
import itertools
from pathlib import Path

def apply_earthmover(event_log, parameters):
    window_size = parameters['window_size']
    traces = earthmover.extractTraces(event_log)
    em_dists = earthmover.calculateDistSeries(traces, window_size)
    change_points_detected = earthmover.visualInspection(em_dists, trim=window_size)

    return change_points_detected


def apply_lcdd(event_log, parameters):

    cp_lcdd = lcdd.calculate(event_log)
    return cp_lcdd


def apply_maaradji_from_cdrift(event_log, parameters):
    window_size = parameters['window_size']
    pvalue = 0.05
    changepoints, pvalues = maaradji.detectChangepoints(event_log, window_size, pvalue, return_pvalues=True)
    return changepoints


def apply_bose_j(event_log, parameters):
    window_size = parameters['window_size']
    measure_window = None
    p_j = bose.detectChange_JMeasure_KS(event_log,window_size, measure_window)
    cp_j = bose.visualInspection(p_j, window_size)
    return cp_j

def apply_bose_wk_ks(event_log, parameters):
    window_size = parameters['window_size']
    measure_window = None
    p_wc = bose.detectChange_WC_KS(event_log, window_size, measure_window)
    cp_wc = bose.visualInspection(p_wc, window_size)
    return cp_wc


def apply_martjushev_j(event_log, parameters):
    window_size = parameters['window_size']
    measure_window = None
    PVALUE = 0.4
    cp_j, p_j = martjushev.detectChange_JMeasure_KS(event_log, window_size, PVALUE, True, measure_window)
    return cp_j

def apply_process_graph(event_log, parameters):
    window_size = parameters['window_size']
    max_window_size = 400
    P_VALUE = 0.05
    cp = process_graph_metrics.detectChange(event_log, window_size,max_window_size, pvalue=P_VALUE)
    return cp

def apply_zheng(event_log, parameters):
    MRID = 500
    EPSILON = 100

    cp = zheng.apply(event_log, MRID, EPSILON)
    # Round Change Points #
    cp = [round(x) for x in cp]

    return cp

def apply_maaradji(event_log, parameters):
    window_size = parameters['window_size']
    changepoints, pvalues = maaradji.detectChangepoints(event_log, window_size,  0.05, return_pvalues=True)
    return changepoints


def apply_change_point_detection(event_log, parameters):
    approach = parameters['method']

    if approach == 'bose_j':
        cp = apply_bose_j(event_log, parameters)
    elif approach == 'bose_wc_ks':
        cp = apply_bose_wk_ks(event_log, parameters)
    elif approach == 'emd':
        cp = apply_earthmover(event_log, parameters)
    elif approach == 'martushev_j':
        cp = apply_martjushev_j(event_log, parameters)
    elif approach == 'prodrift':
        cp = apply_maaradji(event_log, parameters)
    elif approach == 'zheng':
        cp = apply_zheng(event_log, parameters)
    elif approach == 'process_graphs':
        cp = apply_process_graph(event_log, parameters)
    elif approach == 'lcdd':
        cp = apply_lcdd(event_log, parameters)
    else:
        print(f"Approach is not implemented")
    return cp


def main(parameters):
    file_name = f"results_step1_{parameters['window_size'][0]}.csv"
    try:
        input_path = Path(dir_output, file_name)
        results_all = pd.read_csv(input_path)
    except:
        results_all = pd.DataFrame()

    settings = list(itertools.product(parameters['methods'], parameters['window_size']))

    all_paths = get_all_paths_to_event_logs(input_dir=dir_input,
                                            file_endwith='.xes')
    for j, setting in enumerate(settings):
        parameters['method'],  parameters['window_size'] = setting
        for i, path_to_log in enumerate(all_paths):
            parameters = get_eval_parameter(path_to_log, parameters)
            print(f"Setting in progress: {j + 1}/{len(settings)}: {setting}, case: {len(all_paths)}/{i + 1}")
            parameters = get_eval_parameter(path_to_log, parameters)
            event_log = load_event_log(path_to_log)
            parameters['log_size'] = len(event_log)
            change_index = apply_change_point_detection(event_log, parameters)
            result_df = create_report(parameters, change_index)
            results_all = pd.concat([results_all, result_df], ignore_index=True)
            results_all.to_csv(Path(dir_output, file_name))
            timing.report_interim()

    return None


if __name__ == '__main__':
    timing = ExecutionTiming()
    dir_input = Path("../../input", 'dataset_A')
    #dir_output = Path('evaluation_main', 'testing')
    dir_output = Path('../../evaluation', 'step1')
    dir_output.mkdir(parents=True, exist_ok=True)

    parameters = {'methods': ['lcdd', 'emd', 'prodrift', 'bose_j', 'bose_wc_ks', 'martushev_j', 'zheng', 'process_graphs'],
                  'method': ['emd'],
                  'window_sizes': [50, 100, 150, 200],
                  'window_size': [300]}
    main(parameters)
    timing.report_end()
    sys.exit()
