import os, sys
import pandas as pd

import package.classes_axillary
from cdrift.approaches import maaradji
from pm4py.objects.log.importer.xes import importer as xes_importer
import pm4py.util.xes_constants as xes
from pm4py.objects.log.obj import Trace, Event
from typing import FrozenSet, List, Tuple, Counter, Set
import networkx as nx
import numpy as np
from collections import Counter, defaultdict
from scipy.stats import chi2
from scipy.optimize import minimize
from copy import deepcopy
from package import utilities as util
from package.utilities import create_report, get_all_paths_to_event_logs
from tqdm import tqdm
import itertools
from pathlib import Path
from multiprocessing import Pool, RLock, freeze_support, cpu_count



def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(path_to_log, variant=variant, parameters=parameters)
    return event_log


def _transitiveClosure_Cases(case: Trace) -> Set[Tuple[Event, Event]]:
    """A helper function to compute the transitive closure for traces. As this is a special case of transitive closure (transitive closure of a "linear" order), we can make use of this to compute it more efficiently.

    Args:
        case (Trace): The case.

    Returns:
        Set[Tuple[Event, Event]]: A set of the computed relations of the transitive closure of the directly-follows relations of the case.
    """

    relations = set()
    seen: List[Trace] = []
    for i in range(1, len(case) + 1):
        relations.update(
            [(case[-i], s) for s in seen]
            # Add all a relation with all the Events following this one in the Case execution
        )
        seen.append(case[-i])
    return relations


def transitiveReduction(relation: Set[Tuple[str, str]]) -> Set[Tuple[str, str]]:
    """Calculate the transitive reduction of a relation using networkx

    Args:
        relation (Set[Tuple[str,str]]): A set containing tuples indicating the relations.

    Returns:
        Set[Tuple[str,str]]: The transitive reduction of the relation.
    """

    digraph = nx.DiGraph(list(relation))
    reduction = nx.transitive_reduction(digraph)
    return set(reduction.edges())


def _caseToRun(case: Trace, concurrents: Set[Tuple[str, str]], activityName_key: str = xes.DEFAULT_NAME_KEY) -> \
        FrozenSet[Tuple[str, str]]:
    """A helper function to convert a case into a run. Runs defined by Maaradji et al. in Fast And Accurate Business Process Drift Detection.

    Args:
        case (Trace): The case
        concurrents (Set[Tuple[str,str]]): A set of pairs of concurrent activities. These relations are effectively removed from the case, turning it into a partial order.
        activityName_key (str, optional): The key for the activity value in the event log. Defaults to xes.DEFAULT_NAME_KEY.

    Returns:
        FrozenSet[Tuple[str,str]]: A set of directly-follows relations, representing the computed partial order
    """

    # Add an index attribue to each event to discern events that are practically identical (e.g., same activity AND timestamp) (yes, I learned this the hard way)
    for idx, evt in enumerate(case):
        evt['cdrift_index'] = idx

    # Compute the closure of ltdot
    ltdot_closure = _transitiveClosure_Cases(case)
    # Remove the events with concurrent activities
    second_part = {(e1, e2) for e1, e2 in ltdot_closure if
                   (e1[activityName_key], e2[activityName_key]) not in concurrents}
    causality_pi = transitiveReduction(second_part)

    # Abstract down to just activity names
    causality_pi = {(a[activityName_key], b[activityName_key]) for a, b in causality_pi}
    return frozenset(causality_pi)

def get_all_runs(event_log):

    dfs = set([(case[i][xes.DEFAULT_NAME_KEY], case[i+1][xes.DEFAULT_NAME_KEY]) for case in event_log for i in range(len(case)-1)])
    concurrents = {(x,y) for x,y in dfs if (y,x) in dfs}

    runs = []
    trace_to_run = {}
    for case in event_log:
        trace = tuple(x[xes.DEFAULT_NAME_KEY] for x in case)
        if trace in trace_to_run.keys():
            runs.append(trace_to_run[trace])
        else:
            run = _caseToRun(case, concurrents, activityName_key=xes.DEFAULT_NAME_KEY)
            runs.append(run)
            trace_to_run[trace] = run

    return runs


def get_batches_of_size_n(list_value, n: int = 4):
    list_batches = []

    for i in range(len(list_value) - n + 1):
        batch = list_value[i:i + n]
        list_batches.append(batch)
    return list_batches



def apply_maaradji_from_cdrift(event_log, parameters):
    window_size = parameters['window_size']
    pvalue = 0.05
    changepoints, pvalues = maaradji.detectChangepoints(event_log, window_size, pvalue, return_pvalues=True)
    return changepoints

def get_histograms_from_population(data):

    histogram1 = data['window_1']['population']
    histogram2 = data['window_2']['population']
    histogram3 = data['window_3']['population']

    #keys = np.unique(np.concatenate((histogram1, histogram2, histogram3)))
    keys = np.unique(list(histogram1) + list(histogram2) + list(histogram3))

    contingency = np.zeros((3, len(keys)))

    for i, population in enumerate([histogram1, histogram2, histogram3]):
        for j, run in enumerate(keys):
            if run in population:
                contingency[i, j] = population[run]

    return contingency


def nlp_objective(x):
    return sum(np.divide(H2 - np.power(x[0]*H1 + x[1]*H3, 2), (x[0]*H1 + x[1]*H3)))

def get_chi_squared_critical_value(df, alpha: float = .05):
    return chi2.ppf(1 - alpha, df=df)

def nlp_constraint(x):
    return nlp_objective(x) - get_chi_squared_critical_value(df=len(H1) - 1)

def non_linear_optimization(result, parameters):
    opt_method = parameters['opt_method']
    global H1
    global H2
    global H3
    # Get histograms
    contingency = get_histograms_from_population(result)
    H1, H2, H3 = contingency[0], contingency[1], contingency[2]

    x0 = [3, 3]

    # optimize
    #b = (1.0, 5.0)
    #bnds = (b, b, b, b)
    con1 = {'type': 'ineq', 'fun': nlp_constraint}
    cons = ([con1])

    x = []
    solution = minimize(nlp_objective, x0, method=opt_method, constraints=cons)
    if solution.success:
        x = solution.x

    return x


def approach_maaradji_gradual_drift_type_detection(event_log, change_points, parameters):

    indecise = deepcopy(change_points)
    indecise.insert(0, 0)
    indecise.append(len(event_log))
    change_points_pairs = get_batches_of_size_n(indecise, n=2)
    change_points_pairs = [[pair[0], pair[-1]-1]for pair in change_points_pairs]
    sub_log_groups = get_batches_of_size_n(change_points_pairs, n=3)

    change_type = []
    if len(sub_log_groups)==0:
        change_type.append('sudden')
    else:
        for case, sub_log_group in enumerate(sub_log_groups):
            result = defaultdict(dict)
            if len(change_type) > 0 and change_type[-1] == 'gradual_start':
                change_type.append('gradual_end')
                continue
            else:
                for i, sub_log in enumerate(sub_log_group):
                    log = event_log[sub_log[0]:sub_log[1]]
                    run = get_all_runs(log)
                    population = Counter(run)

                    result['window_'+ str(i+1)]['sublog'] = log
                    result['window_'+ str(i+1)]['run'] = run
                    result['window_'+ str(i+1)]['population'] = population
                # Solve the Inequality problems (NLP)
                x = non_linear_optimization(result, parameters=parameters)
                if len(x):
                    change_type.append('gradual_start')
                else:
                    change_type.append('sudden')

        if change_type[-1] == 'gradual_start':
            change_type.append('gradual_end')
        else:
            change_type.append('sudden')


    return change_type


def load_actual_change_points(parameters):
    gold_standard = util.create_and_save_gold_standard_from_drift_info(Path(Path(parameters['path_to_log']).parent.parent, 'drift_info.csv'))
    actual_change_points = gold_standard[gold_standard.log_name == parameters['log_name']].change_point.values[0]
    #print(f"Loaded change points: {actual_change_points}")
    return actual_change_points


def run_maaradji(approach_config):
    path_to_log, method, window_size, opt_method, run_option = approach_config

    par = dict()
    par['path_to_log'] = path_to_log
    par['method'] = method
    par['window_size'] = window_size
    par['opt_method'] = opt_method

    par['log_name'] = Path(path_to_log).name
    par['collection_name'] = Path(path_to_log).parts[-3]
    par['complexity'] = 'na'
    par['noise_level'] = Path(path_to_log).parts[-2]

    event_log = load_event_log(path_to_log)
    par['log_size'] = len(event_log)

    # Calculate change points using prodrift from cdrift project
    if run_option == 'step_2_only':
        change_index = load_actual_change_points(par)
    else:
        change_index = apply_maaradji_from_cdrift(event_log, par)

    # Load actual change points

    if change_index:
        change_moment = [event_log[i][0]['time:timestamp'] for i in change_index]
        change_type = approach_maaradji_gradual_drift_type_detection(event_log, change_index, par)
        result_df = create_report(par, change_index, change_moment, change_type)
    else:
        result_df = create_report(par, ['na'], ['na'], ['na'])

    return result_df


def create_arguments(paths, parameters):

    arguments = [parameters['method'] if isinstance(parameters['method'], list) else [parameters['method']],
                 parameters['window_size'] if isinstance(parameters['window_size'], list) else [parameters['window_size']],
                 parameters['opt_method'] if isinstance(parameters['opt_method'], list) else [parameters['opt_method']],
                 parameters['run_option'] if isinstance(parameters['run_option'], list) else [parameters['run_option']]]

    argument_combinations = list(itertools.product(paths, *arguments))

    return argument_combinations


def callFunction(arg):
    return globals()['run_maaradji'](arg)




def main_multiprocess(num_cores: int = None, parameters: dict = None):

    if num_cores is None:
        num_cores = max(cpu_count() - 2, 1)
        print(f"Number of cpu cores used: {num_cores}")

    results_file_name = f"results_prodrift_python_{parameters['run_option']}.csv"

    results = pd.DataFrame()
    # Create the output directory if it does not exist
    Path(dir_output).mkdir(parents=True, exist_ok=True)

    paths = get_all_paths_to_event_logs(input_dir=dir_input, file_endwith='.xes')
    #paths = paths[0:1]

    arguments = create_arguments(paths, parameters)

    # Multiprocessing
    freeze_support()                # for windows support
    tqdm.set_lock(RLock())          # for managing output contention
    with Pool(num_cores, initializer=tqdm.set_lock, initargs=(tqdm.get_lock(),)) as p:
        for result in tqdm(p.imap(callFunction, arguments),
                           desc="Calculation in progress...",
                           total=len(arguments)):
            results = pd.concat([results, result], ignore_index=True)

    results.to_csv(Path(dir_output, results_file_name), index=False)

    return None


if __name__ == '__main__':
    timing = package.classes_axillary.ExecutionTiming()
    dir_input = Path("../../../input", 'set_A')
    #dir_output = Path('evaluation', 'prodrift_python')
    dir_output = Path('../../../evaluation', 'approach', 'prodrift')
    dir_output.mkdir(parents=True, exist_ok=True)
    parameters = {'method': 'prodrift_py',
                  'window_size': 400,
                  'opt_method': 'BFGS',
                  'run_option': 'step_2_only',
                  #'run_option': 'steps_1_2',
                  'dir_input': dir_input,
                  'dir_output': dir_output}
    main_multiprocess(parameters=parameters)
    timing.report_end()
    sys.exit()
