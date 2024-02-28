import sys
from pathlib import Path

from cdrift.approaches import process_graph_metrics, bose, zheng, earthmover, lcdd, martjushev, maaradji
from evaluation_paper.evaluate import get_actual_change_point_and_type
from package import utilities as util, configurations as config


def apply_process_graphs(event_log):
    WINDOW_SIZE = 400
    MAX_WINDOW_SIZE = 400
    P_VALUE = 0.005
    cp = process_graph_metrics.detectChange(event_log, WINDOW_SIZE, MAX_WINDOW_SIZE, pvalue=P_VALUE)
    return cp


def apply_bose_j(event_log):
    windowSize = 100
    step_size = 2
    pvals_j = bose.detectChange_JMeasure_KS_Step(log=event_log, windowSize=windowSize, step_size=step_size)
    cp_j = bose.visualInspection_Step(pvals_j, windowSize)
    return cp_j

def apply_bose_wc(event_log):
    windowSize = 200
    step_size = 2
    pvals_wc = bose.detectChange_WC_KS(log=event_log, windowSize=windowSize, step_size=step_size)
    cp_wc = bose.visualInspection_Step(pvals_wc, windowSize)
    return cp_wc


def apply_zheng(event_log):
    MRID = 800
    EPSILON = 240
    change_points_detected = zheng.apply(event_log, MRID, EPSILON)
    return change_points_detected


def apply_earthmover(event_log):
    window_size = 600
    traces = earthmover.extractTraces(event_log)
    em_dists = earthmover.calculateDistSeries(traces, window_size)
    change_points_detected = earthmover.visualInspection(em_dists, trim=window_size)

    return change_points_detected


def apply_LCDD(event_log):
    complete_window_size = 600
    detection_window_size = 600
    stable_period = 5
    change_points_detected = lcdd.calculate(event_log, complete_window_size, detection_window_size, stable_period)
    return change_points_detected


def apply_martjushev_adwin_j(event_log):
    min_window = 200
    max_window = 400
    pvalue = 0.4
    step_size = 50
    cps_detected = martjushev.detectChange_ADWIN_JMeasure_KS(event_log, min_window, max_window, pvalue, step_size)
    return cps_detected


def apply_prodrift(event_log):
    window_size = 150
    step_size = 2
    changepoints, pvalues = maaradji.detectChangepoints_Stride(event_log, window_size, step_size, return_pvalues=True)
    return changepoints


def change_point_detection(event_log, parameters: dict = {}):
    method = parameters['method']
    try:
        if method == 'emd':
            change_points_detected = apply_earthmover(event_log)
        elif method == 'prodrift':
            change_points_detected = apply_prodrift(event_log)
        elif method == 'zheng':
            change_points_detected = apply_zheng(event_log)
        elif method == 'bose_j':
            change_points_detected = apply_bose_j(event_log)
        elif method == 'bose_wc':
            change_points_detected = apply_bose_wc(event_log)
        elif method == 'process_graphs':
            change_points_detected = apply_process_graphs(event_log)
        elif method == 'lcdd':
            change_points_detected = apply_LCDD(event_log)
        elif method == 'adwin_j':
            change_points_detected = apply_martjushev_adwin_j(event_log)

        else:
            print(f"Approach {method} is not implemented")
            sys.exit()

    except:
        print(f"Change point detection failed: {method} approach, parameters: {parameters}")
        change_points_detected = []

    return change_points_detected


def change_point_detection_load(path_to_log):
    gold_standard = util.create_and_save_gold_standard_from_drift_info(Path(config.DEFAULT_INPUT_DIR, 'drift_info.csv'))
    actual_cp_and_type = get_actual_change_point_and_type(gold_standard, {'log_name': Path(path_to_log).name})

    return actual_cp_and_type
