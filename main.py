import sys, pandas as pd
from package import configurations as config
from package import utilities as util
from pm4py.objects.log.importer.xes import importer as xes_importer
from cdrift.approaches import earthmover, maaradji, zheng, bose, process_graph_metrics, lcdd, martjushev
from package.axillary_classes import ColumnNames, EventAttributeNames, ChangeType, \
    DriftType, TrendTypes, RelationChangeType
from copy import deepcopy
from collections import defaultdict, Counter
from tqdm import tqdm
from pm4py.algo.filtering.log.attributes import attributes_filter
import numpy as np
from multiprocessing import Pool, RLock, freeze_support, cpu_count
import itertools
from package.utilities import get_all_paths_to_event_logs, remove_outliers_iqr
from pathlib import Path
from evaluation_paper.evaluate_main import get_actual_change_point_and_type
from package.classes import ChangePoint, ProcessChange, Drift


def apply_process_graphs(event_log):
    WINDOW_SIZE = 300
    MAX_WINDOW_SIZE = 400
    P_VALUE = 0.1
    cp = process_graph_metrics.detectChange(event_log, WINDOW_SIZE, MAX_WINDOW_SIZE, pvalue=P_VALUE)
    return cp


def apply_bose_j(event_log):
    windowSize = 150
    step_size = 2
    pvals_j = bose.detectChange_JMeasure_KS_Step(log=event_log, windowSize=windowSize, step_size=step_size)
    cp_j = bose.visualInspection_Step(pvals_j, windowSize)
    return cp_j


def apply_zheng(event_log):
    MRID = 600
    EPSILON = 180
    change_points_detected = zheng.apply(event_log, MRID, EPSILON)
    return change_points_detected


def approach_earthmover(event_log):
    window_size = 150
    traces = earthmover.extractTraces(event_log)
    em_dists = earthmover.calculateDistSeries(traces, window_size)
    change_points_detected = earthmover.visualInspection(em_dists, trim=window_size)

    return change_points_detected


def apply_LCDD(event_log):
    complete_window_size = 400
    detection_window_size = 400
    stable_period = 5
    change_points_detected = lcdd.calculate(event_log, complete_window_size, detection_window_size, stable_period)
    return change_points_detected


def apply_martjushev_adwin_j(event_log):
    min_window = 200
    max_window = 700
    pvalue = 0.4
    step_size = 20
    cps_detected = martjushev.detectChange_ADWIN_JMeasure_KS(event_log, min_window, max_window, pvalue, step_size)
    return cps_detected


def apply_prodrift(event_log):
    window_size = 400
    step_size = 2
    changepoints, pvalues = maaradji.detectChangepoints_Stride(event_log, window_size, step_size, return_pvalues=True)
    return changepoints


def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(path_to_log, variant=variant, parameters=parameters)
    return event_log


def change_point_detection(event_log, parameters: dict = {}):
    method = parameters['method']
    try:
        if method == 'emd':
            change_points_detected = approach_earthmover(event_log)
        elif method == 'prodrift':
            change_points_detected = apply_prodrift(event_log)
        elif method == 'zheng':
            change_points_detected = apply_zheng(event_log)
        elif method == 'bose_j':
            change_points_detected = apply_bose_j(event_log)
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


def change_type_detection(event_log, change_points):
    # window_ids = [str(i) for i in range(1, len(change_points) + 2)]
    change_type_predicted = []

    if len(window_ids) < 2:
        # If there is only one window, then there is no drifts
        # TODO: make sure the code runs
        TypeError("There are no drifts")
    elif len(window_ids) == 2:
        # If there are only two windows, then there can be only a sudden drift
        change_type_predicted.append(ChangeType.sudden.value)
    else:
        windows_batches = util.get_batches_of_size_n(window_ids, n=3)
        for decision_moment in range(len(window_ids) - 1):
            # If the previous change type was gradual start, then the next one is gradual end
            if len(change_type_predicted) > 0 and change_type_predicted[-1] == ChangeType.gradual_start.value:
                change_type_predicted.append(ChangeType.gradual_end.value)
                continue
            if decision_moment == len(windows_batches):
                change_type_predicted.append(ChangeType.sudden.value)
                continue
            batch = windows_batches[decision_moment]
            gradual_change = decide_on_change_type(batch)

            if gradual_change:
                change_type_predicted.append(ChangeType.gradual_start.value)
            else:
                change_type_predicted.append(ChangeType.sudden.value)

    return change_type_predicted


def calc_timeframe_for_event_windows(event_log, log_change_moments):
    # transform dataframe to a list for a given event log
    timeframe_for_event_windows = list(log_change_moments)
    timeframe_for_event_windows = [pd.Timestamp(x) for x in timeframe_for_event_windows]

    timestamps_dict = attributes_filter.get_attribute_values(event_log,
                                                             EventAttributeNames.timestamp.value)
    timestamps = list(timestamps_dict.keys())
    timestamps = [x.replace(tzinfo=None) for x in timestamps]

    timeframe_for_event_windows.append(pd.Timestamp(min(timestamps)))
    timeframe_for_event_windows.append(pd.Timestamp(max(timestamps)) + pd.Timedelta(seconds=1))

    timeframe_for_event_windows.sort()

    return timeframe_for_event_windows


def calc_behavioral_representation_dict(event_log, detected_cp):
    # window_ids = [str(i) for i in range(1, len(detected_cp) + 2)]
    windows_timeframe = calc_timeframe_for_event_windows(event_log, detected_cp)

    cases_per_window = defaultdict(list)
    behavioral_representation = defaultdict(list)
    for key in window_ids:
        behavioral_representation[key] = []
        cases_per_window[key] = 0

    for trace_id, trace in tqdm(enumerate(event_log), desc='Behavioral representation calc in progress'):
        trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
        window_indices = [i for i, t in enumerate(windows_timeframe) if t > trace_start_event_time][0]
        window_id = window_ids[window_indices - 1]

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

            behavioral_representation[window_id].append(directly_follows)
        cases_per_window[window_id] += 1

    for window_id, directly_follows in behavioral_representation.items():
        behavioral_representation[window_id] = Counter(directly_follows)

    behrepr_df = pd.DataFrame.from_dict(behavioral_representation)
    behrepr_df.fillna(0, inplace=True)
    # TODO: check how many cells are replaced with 0!
    behrepr_df[behrepr_df == 1.0] = 0
    return behrepr_df, cases_per_window


def calc_behavioral_repr_df_freq(behrepr_df):
    behrepr_df = behrepr_df / behrepr_df.sum(axis=0) * 100
    behrepr_df = behrepr_df.fillna(0)
    behrepr_df = behrepr_df.loc[~(behrepr_df == 0).all(axis=1)]
    behavioral_repr_df_freq = behrepr_df

    return behavioral_repr_df_freq


def calc_behavioral_repr_df_freq_case_based(behrepr_df, cases_per_window):
    series = pd.Series(cases_per_window)
    cases_per_window_df = pd.DataFrame(series, columns=['cases_per_window'])

    behavioral_repr_df_freq = deepcopy(behrepr_df)
    behavioral_repr_df_freq = behavioral_repr_df_freq / cases_per_window_df.T.values * 100
    behavioral_repr_df_freq = behavioral_repr_df_freq.fillna(0)
    behavioral_repr_df_freq = behavioral_repr_df_freq.loc[~(behavioral_repr_df_freq == 0).all(axis=1)]

    return behavioral_repr_df_freq


def calc_change_rates(behavioral_repr_df_freq):
    behavioral_repr_df_freq_change_rates = deepcopy(behavioral_repr_df_freq)

    for i_column, column in enumerate(behavioral_repr_df_freq_change_rates):
        if i_column > 0:
            column_previous = behavioral_repr_df_freq_change_rates.iloc[:, i_column - 1].name
            rate = round(behavioral_repr_df_freq_change_rates[column].div(
                behavioral_repr_df_freq_change_rates[column_previous]) * 100 - 100, 2)

            new_column_name = str(column_previous) + ColumnNames.change_rate_short.value + str(column)
            behavioral_repr_df_freq_change_rates[new_column_name] = rate

    behavioral_repr_df_freq_change_rates = behavioral_repr_df_freq_change_rates.filter(
        regex=ColumnNames.change_rate_short.value)
    behavioral_repr_df_freq_change_rates.replace(np.inf, 100.0, inplace=True)
    behavioral_repr_df_freq_change_rates.fillna(0, inplace=True)

    return behavioral_repr_df_freq_change_rates


def calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA, noise_par=config.PAR_NOISE):
    data = behrepr_df_freq.join(behrepr_df_freq_change_rates)

    all_change_rate_list = []
    for index, row in data.filter(regex=ColumnNames.change_rate_short.value).iterrows():
        for rate_index, rate in row.items():
            rate_index_w1 = rate_index.split('->')[0]
            rate_index_w2 = rate_index.split('->')[-1]
            if rate == 0.0 and (data.loc[index, rate_index_w1] == 0 or data.loc[index, rate_index_w2] == 0):
                continue
            elif rate == 100.0 and data.loc[index, rate_index_w1] == 0:
                continue
            elif rate == -100.0 and data.loc[index, rate_index_w2] == 0:
                continue
            elif (data.loc[index, rate_index_w1] + data.loc[index, rate_index_w2]).sum() < noise_par:
                continue
            else:
                all_change_rate_list.append(rate)
    q1 = alpha
    q3 = 100 - alpha

    all_change_rate_list = remove_outliers_iqr(all_change_rate_list)
    # TODO: remove if noise is not relevant anymore
    try:
        Q1 = np.percentile(all_change_rate_list, q1, interpolation='midpoint')
        Q3 = np.percentile(all_change_rate_list, q3, interpolation='midpoint')
    except:
        print(f"All_change_rate_list has less than 10 values. Use noise parameter of 0")
        Q1, Q3 = calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA, noise_par=0)

    return Q1, Q3


def add_change_trends(data):
    constant_lower, constant_upper = calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA,
                                                                          noise_par=config.PAR_NOISE)

    created_column_names_for_trends = set()
    for row, row_data in data.filter(regex=ColumnNames.change_rate_short.value).iterrows():
        for key, rate in row_data.items():
            window_id_1 = key.split(ColumnNames.change_rate_short.value)[0]
            window_id_2 = key.split(ColumnNames.change_rate_short.value)[1]
            new_column_name = window_id_1 + ColumnNames.trend.value + window_id_2
            created_column_names_for_trends.add(new_column_name)
            if data.loc[row, ColumnNames.noise.value]:
                data.at[row, new_column_name] = TrendTypes.noise.value
            elif data.loc[row, key] == - 100.0:
                data.at[row, new_column_name] = TrendTypes.decrease.value
            elif data.loc[row, key] == 100.0 and row_data[0] == 0.0:
                data.at[row, new_column_name] = TrendTypes.increase.value
            elif constant_upper >= rate > constant_lower:
                data.at[row, new_column_name] = TrendTypes.constant.value
            elif data.loc[row, key] > 0:
                data.at[row, new_column_name] = TrendTypes.increase.value
            elif data.loc[row, key] < 0:
                data.at[row, new_column_name] = TrendTypes.decrease.value
            else:
                data.at[row, new_column_name] = TrendTypes.unknown.value
                ValueError("Unknown type")

        trend_values = list(data.loc[row, list(created_column_names_for_trends)].values)
        # Check if there is a single constant trend and if both rates have the same sign -> gradual
        if TrendTypes.constant.value in trend_values and len(set(trend_values)) > 1:
            if all(rate > 0 for rate in row_data.values):
                data.loc[row, list(created_column_names_for_trends)] = [TrendTypes.increase.value] * len(
                    trend_values)
            elif all(rate < 0 for rate in row_data.values):
                data.loc[row, list(created_column_names_for_trends)] = [TrendTypes.decrease.value] * len(
                    trend_values)
            else:
                pass

    return data


def add_change_trend_types_detected(data):
    new_column_name = ColumnNames.change_type.value
    for row, row_data in data.filter(regex=ColumnNames.trend.value).iterrows():
        row_data_length = len(list(row_data.values))
        if list(row_data.values) == [TrendTypes.constant.value] * row_data_length:
            data.loc[row, new_column_name] = RelationChangeType.none.value
        elif list(row_data.values) == [TrendTypes.noise.value] * row_data_length:
            data.loc[row, new_column_name] = RelationChangeType.none.value
        elif list(row_data.values) == [TrendTypes.increase.value] * row_data_length:
            data.loc[row, new_column_name] = RelationChangeType.gradual.value
        elif list(row_data.values) == [TrendTypes.decrease.value] * row_data_length:
            data.loc[row, new_column_name] = RelationChangeType.gradual.value
        else:
            data.loc[row, new_column_name] = RelationChangeType.sudden.value

    return data


def decide_if_gradual_change_type(data, option: str = None):
    if option == 'weight':
        result = data.groupby(ColumnNames.change_type.value).sum(ColumnNames.weight.value)[
            ColumnNames.weight.value]
    else:
        result = data.groupby(ColumnNames.change_type.value)[ColumnNames.change_type.value].count()

    for name in RelationChangeType:
        try:
            result.loc[name.value]
        except:
            result.loc[name.value] = 0

    decision = result.loc[RelationChangeType.gradual.value] > result.loc[RelationChangeType.sudden.value]

    return decision


def add_weigths_trace_based(data):
    temp = data.filter(regex=ColumnNames.percent.value)
    # data[ColumnNames.weight.value] = round((temp / temp.sum().sum() * 100).sum(axis=1), 2)
    data[ColumnNames.weight.value] = round(temp.mean(axis=1), 2)
    data[ColumnNames.weight.value] = round(
        data[ColumnNames.weight.value].div(data[ColumnNames.weight.value].sum()) * 100, 2)
    return data


def add_noise_indicator(data):
    temp = data.filter(regex=ColumnNames.weight.value)
    temp.sort_values(by=[ColumnNames.weight.value], ascending=True, inplace=True)
    temp[ColumnNames.cumsum_weight.value] = temp[ColumnNames.weight.value].cumsum()
    temp[ColumnNames.noise.value] = (temp[ColumnNames.cumsum_weight.value] <= config.PAR_NOISE)
    data = pd.merge(data, temp[ColumnNames.noise.value], left_index=True, right_index=True)

    return data


def add_change_rates(data, batch):
    temp_columns = [value for value in behrepr_df_freq_change_rates.columns if
                    value.split(ColumnNames.change_rate_short.value)[0] in batch and
                    value.split(ColumnNames.change_rate_short.value)[-1] in batch]
    data = pd.merge(data, behrepr_df_freq_change_rates[temp_columns], left_index=True,
                    right_index=True)
    return data


def add_relative_frequencies(data, batch):
    percent_batch = behrepr_df_freq[batch]
    new_column_names = [v + ColumnNames.percent.value for v in percent_batch.columns.tolist()]
    percent_batch.set_axis(new_column_names, axis='columns', inplace=True)
    data = pd.merge(data, percent_batch, left_index=True, right_index=True)

    return data


def decide_on_change_type(batch):
    data = deepcopy(behrepr_df[batch])  # get frequencies for a batch
    data = data.loc[~(data == 0).all(axis=1)]  # take relevant frequencies (>0)
    data = add_relative_frequencies(data, batch)
    # data = add_weigths(data)
    data = add_weigths_trace_based(data)
    data = add_noise_indicator(data)
    data = add_change_rates(data, batch)
    data = add_change_trends(data)
    data = add_change_trend_types_detected(data)
    # br_df_batch = add_change_types_actual(br_df_batch, approach_global, batch)
    gradual_change_decision = decide_if_gradual_change_type(data, option='weight')

    return gradual_change_decision


def report_tempalte(parameters):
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
        'config_noise': config.PAR_NOISE,
        'config_similarity': config.SIMILARITY,
        'config_incremental': config.INCREMENTAL_DRIFT_PAR,
        'config_recurring': config.RECURRING_DRIFT_PAR,
        'config_steps': config.APPROACH_STEPS
    }
    return template_record


def create_report(parameters, drift_collection, all_change_points):
    template_record = report_tempalte(parameters)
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
    # TODO: maybe rename drift ids for aesthetic reasons?
    return result


def calc_behavioral_similarity(sim_method: str = config.SIMILARITY):
    if sim_method == 'cosine':
        similarities = util.calculate_cosine_similarity(behrepr_df)
    else:
        sys.exit()
    # sim_df_euclidean_min_max = util.calculate_euclidean_similarity_min_max_normalization(behrepr_df)
    # sim_df_euclidean_max = util.calculate_euclidean_similarity_max_normalization(behrepr_df)
    # sim_df_euclidean_norm = util.calculate_euclidean_similarity_norm_based(behrepr_df)
    # sim_df_jaccard = util.calculate_jaccard_similarity(behrepr_df)
    # sim_df_pearson_corr = util.calculate_pearson_correlation(behrepr_df)
    #
    # behavioral_repr_similarity_df_all = {'sim_df_euclidean_min_max': sim_df_euclidean_min_max,
    #                                           'sim_df_euclidean_max': sim_df_euclidean_max,
    #                                           'sim_df_euclidean_norm': sim_df_euclidean_norm,
    #                                           'sim_df_cosine': sim_df_cosine,
    #                                           'sim_df_jaccard': sim_df_jaccard,
    #                                           'sim_df_pearson_corr': sim_df_pearson_corr}

    return similarities


def find_process_changes_from_change_points(seq_of_change_points, all_process_changes):
    seq_incr_process_change_ids = []
    for subseq in seq_of_change_points:
        process_change_ids_rel_sub = []
        for cp in subseq:
            for change_point in all_process_changes:
                change_point_cp_ids = set([change_point.change_start.id, change_point.change_end.id])
                if cp.id in change_point_cp_ids:
                    process_change_ids_rel_sub.append(change_point.id)
        seq_incr_process_change_ids.append(sorted(list(set(process_change_ids_rel_sub))))

    return seq_incr_process_change_ids


def detect_incremental_drifts(drift_collection_recurring, all_process_changes, all_change_points):
    MIN_SEQUENCE_LENGTH = 2

    # Get already assigned to recurring drifts change point ids
    assigned_rec_change_points = sorted(
        {c.change_start.id for drift in drift_collection_recurring for c in drift.drift_process_changes} |
        {c.change_end.id for drift in drift_collection_recurring for c in drift.drift_process_changes}
    )

    # Initialize main and interim sequences for incremental changes
    incr_sequences = []
    current_sequence = []
    # For all change points
    for change_point in all_change_points:
        # Check if it is assigned and if the similarity is above the threshold
        is_rec_change_point = change_point.id in assigned_rec_change_points
        sim_value = behrepr_similarity.loc[change_point.window_id_before, change_point.window_id_after]
        if not is_rec_change_point and sim_value > config.INCREMENTAL_DRIFT_PAR / 100:
            # If so, add change point to the list if the list is
            if not current_sequence or current_sequence[-1].id == change_point.id - 1:
                current_sequence.append(change_point)
            else:
                if len(current_sequence) >= MIN_SEQUENCE_LENGTH:
                    incr_sequences.append(current_sequence)
                current_sequence = [change_point]

    if len(current_sequence) >= MIN_SEQUENCE_LENGTH:
        incr_sequences.append(current_sequence)

    # Find relevant process changes from change points
    incremental_process_changes = find_process_changes_from_change_points(incr_sequences, all_process_changes)
    incremental_process_changes = [seq for seq in incremental_process_changes if len(seq) > 1]

    # Define incremental drifts
    drift_collection = define_complex_drift_instances(incremental_process_changes,
                                                      all_process_changes,
                                                      DriftType.complex_incremental.value)

    return drift_collection


def find_recurring_change_patterns(recurring_process_changes):
    rec_change_id_clusters = [[instance.id for instance in cluster] for cluster in recurring_process_changes]

    recurring_drift_change_ids = []
    current_sequence = []

    for id_cluster in rec_change_id_clusters:
        if not current_sequence or id_cluster[0] <= current_sequence[-1]:
            # If there is an overlap, extend the current sequence
            current_sequence.extend(id_cluster)
        else:
            # If there is no overlap, start a new sequence
            recurring_drift_change_ids.append(current_sequence)
            current_sequence = id_cluster

    # Append the last sequence
    if current_sequence:
        recurring_drift_change_ids.append(current_sequence)

    recurring_drift_change_ids_sorted = [sorted(sublist) for sublist in recurring_drift_change_ids]
    return recurring_drift_change_ids_sorted


def define_simple_drift_instances(all_non_assigned_process_changes):
    drift_collection = []
    if len(all_non_assigned_process_changes) > 0:
        for process_change in all_non_assigned_process_changes:
            if process_change.change_type == ChangeType.sudden.value:
                drift_instance = Drift(DriftType.simple_sudden.value, [process_change])
            else:
                drift_instance = Drift(DriftType.simple_gradual.value, [process_change])
            drift_collection.append(drift_instance)

    return drift_collection


def define_complex_drift_instances(drift_change_id_groups, all_changes, drift_type):
    drift_collection = []
    if len(drift_change_id_groups) > 0:
        for drift_change_id_group in drift_change_id_groups:
            drift_process_changes = []
            for change_id in drift_change_id_group:
                process_change_instance = [instance for instance in all_changes if instance.id == change_id]
                drift_process_changes.append(process_change_instance[0])
            recurring_drift_instance = Drift(drift_type, drift_process_changes)
            drift_collection.append(recurring_drift_instance)

    return drift_collection


def detect_recurring_drifts(all_process_changes):
    # Initialize a set to store detected subsets of recurring process changes
    recurring_process_changes = []

    # Extend process_change sequence with c_0
    log_start_change_point = ChangePoint(0, 'log_start', ChangeType.sudden.value, 'na', 0, id=0)
    process_change_instance_0 = ProcessChange(change_type=ChangeType.sudden.value,
                                              change_point_start=log_start_change_point,
                                              change_point_end=log_start_change_point,
                                              window_id_before='na',
                                              window_id_after=all_process_changes[0].window_id_before,
                                              id=0)
    all_process_changes_ext = [process_change_instance_0, *all_process_changes]

    # For each process change...
    for i, process_change_i in enumerate(all_process_changes_ext):
        # ... that is not already assigned
        if process_change_i.id not in [item.id for cluster in recurring_process_changes for item in cluster]:
            # Initialize cluster
            recurring_process_changes_cluster = [process_change_i]
            # For each indirect successor
            for j, process_change_j in enumerate(all_process_changes_ext[i + 2:]):
                pv_i = process_change_i.window_id_after
                pv_j = process_change_j.window_id_after
                # Consider behavioral similarity
                #if behrepr_similarity.loc[pv_i, pv_j] >= config.RECURRING_DRIFT_PAR / 100:
                if behrepr_similarity.loc[pv_i, pv_j] >= config.RECURRING_DRIFT_PAR / 100 and\
                        process_change_j.id - 1 not in [pc.id for pc in recurring_process_changes_cluster]:
                    recurring_process_changes_cluster.append(process_change_j)
            # Add cluster to the main list if there is more than one process change in the cluster
            if len(recurring_process_changes_cluster) > 1:
                recurring_process_changes.append(recurring_process_changes_cluster)

    # Detect recurring change patterns and define recurring drifts
    recurring_drift_change_id_groups = find_recurring_change_patterns(recurring_process_changes)
    drift_collection = define_complex_drift_instances(recurring_drift_change_id_groups, all_process_changes_ext,
                                                      DriftType.complex_recurring.value)

    return drift_collection


def detect_simple_drifts(all_process_changes, drift_collection_recurring, drift_collection_incremental):
    drift_collection = drift_collection_recurring + drift_collection_incremental
    drift_collection_assigned_process_change_ids = [change.id for drift in drift_collection for change in
                                                    drift.drift_process_changes]
    all_non_assigned_process_changes = [pc for pc in all_process_changes if
                                        pc.id not in drift_collection_assigned_process_change_ids]
    drift_collection_simple = define_simple_drift_instances(all_non_assigned_process_changes)

    return drift_collection_simple


def step_3_drift_detection(all_process_changes, all_change_points):
    drift_collection_recurring = detect_recurring_drifts(all_process_changes)
    drift_collection_incremental = detect_incremental_drifts(drift_collection_recurring, all_process_changes,
                                                             all_change_points)
    drift_collection_simple = detect_simple_drifts(all_process_changes, drift_collection_recurring,
                                                   drift_collection_incremental)
    drift_collection = drift_collection_recurring + drift_collection_incremental + drift_collection_simple
    return drift_collection


def approach_step_1(event_log, parameters):
    if '1' in config.APPROACH_STEPS:
        change_index = change_point_detection(event_log, parameters=parameters)
    else:
        change_points_and_types_actual = change_point_detection_load(parameters['path_to_log'])
        change_index = [item[0] for item in change_points_and_types_actual]

    return change_index


def create_change_point_instances(change_index, change_moments, change_type, window_ids):
    fields_zipped = zip(change_index, change_moments, change_type, window_ids[:-1], window_ids[1:])
    all_change_points = [ChangePoint(trace_id, timestamp, type, w_before, w_after) for
                         trace_id, timestamp, type, w_before, w_after in fields_zipped]
    return all_change_points


def create_process_change_instances(all_change_points):
    all_process_changes = []

    for i, change_point in enumerate(all_change_points):
        print(change_point.type)
        if change_point.type == ChangeType.sudden.value:
            process_change_instance = ProcessChange(change_type=ChangeType.sudden.value,
                                                    change_point_start=change_point,
                                                    change_point_end=change_point,
                                                    window_id_before=change_point.window_id_before,
                                                    window_id_after=change_point.window_id_after)
        elif change_point.type == ChangeType.gradual_start.value:
            process_change_instance = ProcessChange(change_type=ChangeType.gradual.value,
                                                    change_point_start=change_point,
                                                    change_point_end=all_change_points[i + 1],
                                                    window_id_before=change_point.window_id_before,
                                                    window_id_after=all_change_points[i + 1].window_id_after)
        else:
            continue

        all_process_changes.append(process_change_instance)

    return all_process_changes


def approach(path_to_log, parameters):
    global window_ids
    global behrepr_df
    global behrepr_df_freq
    global behrepr_df_freq_change_rates
    global behrepr_similarity

    # Set framework configurations
    config.RECURRING_DRIFT_PAR = parameters['recurring']
    config.INCREMENTAL_DRIFT_PAR = parameters['incremental']
    config.PAR_NOISE = parameters['noise']
    config.CONSTANT_ALPHA = parameters['alpha']

    # Load event log and set corresponding parameters
    event_log = load_event_log(path_to_log)
    parameters['log_size'] = len(event_log)
    parameters['path_to_log'] = path_to_log

    # Framework step 1: detect change points
    change_index = approach_step_1(event_log, parameters)
    if len(change_index) == 0:
        result = create_report(parameters, drift_collection=[], all_change_points=[])
    else:
        change_moments = [event_log[int(i)][0][EventAttributeNames.timestamp.value]
            if 0 <= i < len(event_log)
            else event_log[len(event_log)-1][0][EventAttributeNames.timestamp.value]
            for i in change_index]
        #change_moments = [event_log[int(i)][0][EventAttributeNames.timestamp.value] for i in change_index if
        #                  i < len(event_log) and i >= 0]
        window_ids = [str(i) for i in range(len(change_index) + 1)]

        # TODO: group into preprocessing function
        behrepr_df, cases_per_window = calc_behavioral_representation_dict(event_log, change_moments)
        if parameters['normalization'] == 'case_based':
            behrepr_df_freq = calc_behavioral_repr_df_freq_case_based(behrepr_df, cases_per_window)
        else:
            behrepr_df_freq = calc_behavioral_repr_df_freq(behrepr_df)

        behrepr_df_freq_change_rates = calc_change_rates(behrepr_df_freq)
        behrepr_similarity = calc_behavioral_similarity(sim_method=config.SIMILARITY)
        # TODO: END

        # TODO: integrate the if statement into the change type detection algorithm
        if '2' in config.APPROACH_STEPS:
            change_type = change_type_detection(event_log, change_moments)
        else:
            change_points_and_types_actual = change_point_detection_load(parameters['path_to_log'])
            change_type = [item[1] for item in change_points_and_types_actual]

        all_change_points = create_change_point_instances(change_index, change_moments, change_type, window_ids)
        all_process_changes = create_process_change_instances(all_change_points)
        # Detected drift collection
        drift_collection = step_3_drift_detection(all_process_changes, all_change_points)

        result = create_report(parameters, drift_collection, all_change_points)

    ChangePoint.last_assigned_id = 0
    ProcessChange.last_assigned_id = 0
    Drift.last_assigned_id = 0

    return result


def change_point_detection_load(path_to_log):
    gold_standard = util.create_and_save_gold_standard_from_drift_info(Path(config.DEFAULT_INPUT_DIR, 'drift_info.csv'))
    actual_cp_and_type = get_actual_change_point_and_type(gold_standard, {'log_name': Path(path_to_log).name})

    return actual_cp_and_type


def callFunction(arg):
    path_to_log, incremental, recurring, alpha, noise = arg

    arg_dict = {'incremental': incremental,
                'recurring': recurring,
                'alpha': alpha,
                'noise': noise,
                'method': config.STEP1['method'],
                'normalization': config.STEP1['normalization'],
                'log_name': Path(path_to_log).name,
                'noise_level': Path(path_to_log).parent.name,
                'collection_name': Path(path_to_log).parent.parent.name,
                'complexity': 'na'}

    return globals()['approach'](path_to_log, arg_dict)


def create_arguments(paths):
    arguments = [config.INCREMENTAL_DRIFT_PAR if isinstance(config.INCREMENTAL_DRIFT_PAR, list) else [
        config.INCREMENTAL_DRIFT_PAR],
                 config.RECURRING_DRIFT_PAR if isinstance(config.RECURRING_DRIFT_PAR, list) else [
                     config.RECURRING_DRIFT_PAR],
                 config.CONSTANT_ALPHA if isinstance(config.CONSTANT_ALPHA, list) else [config.CONSTANT_ALPHA],
                 config.PAR_NOISE if isinstance(config.PAR_NOISE, list) else [config.PAR_NOISE]]

    argument_combinations = list(itertools.product(paths, *arguments))

    return argument_combinations


def main_multiprocess(num_cores: int = None):
    if num_cores is None:
        num_cores = cpu_count() - 2

    # Create arguments for the evaluation function
    paths = get_all_paths_to_event_logs(input_dir=config.DEFAULT_INPUT_DIR, file_endwith='.xes')
    #paths = [path for path in paths if Path(path).parts[-1] == "log_26_1692952272.xes" and Path(path).parts[-2] == 'without_noise']
    arguments = create_arguments(paths)

    # Set output file name/path and create the directory
    output_file_name = f"results_{config.STEP1['method']}_{config.APPROACH_STEPS}_{config.DEFAULT_INPUT_DIR.parts[-1]}.csv"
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
    timing = util.ExecutionTiming()
    main_multiprocess()
    timing.report_end()
    sys.exit()
