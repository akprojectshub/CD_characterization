import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
from package import configurations as config
from package.axillary_classes import DriftType, ChangeType, ResultsData, ColumnNames
from copy import deepcopy


def collapse_gradual_change_window(change_types_predicted):
    detected_drift_types = []
    skip = False
    for i, type in enumerate(change_types_predicted):
        if skip:
            skip = False
            continue
        else:
            if type == ChangeType.sudden.value:
                detected_drift_types.append([i+1, ChangeType.sudden.value])

            elif type == ChangeType.gradual_start.value:
                detected_drift_types.append([i+1, ChangeType.gradual.value])
                skip =True
            else:
                pass
    return detected_drift_types




def drift_type_detection(approach_global):

    # TODO: WIP: update this function!!! (use detected results approach variable to store the results)

    print()
    #change_types_detected = approach_global.detection_results.change_type
    #change_types_collapsed = collapse_gradual_change_window(change_types_detected)
    #change_types_collapsed = detect_incremental_drifts(approach_global, change_types_collapsed)







    return approach_global.detection_results


def detect_simple_drift_types(detected_drift_types, change_types_collapsed):
    output = []

    for i, value in enumerate(change_types_collapsed):
        if value[-1] == ChangeType.gradual.value or value[-1] == ChangeType.gradual.value:
            if detected_drift_types[i] == DriftType.default.value:
                output.append(DriftType.simple_gradual.value)
                output.append(DriftType.simple_gradual.value)
            else:
                output.append(detected_drift_types[i])
                output.append(detected_drift_types[i])
        else:
            if detected_drift_types[i] == DriftType.default.value:
                output.append(DriftType.simple_sudden.value)
            else:
                output.append(detected_drift_types[i])

    return output

# def detect_simple_drift_types(detected_drift_types, change_types_predicted):
#
#     for i, type in enumerate(detected_drift_types):
#         if type == DriftType.other.value:
#             detected_drift_types[i] = change_types_predicted[i]
#
#     return detected_drift_types



def detect_incremental_drifts(approach_global, change_types_collapsed):

    #relevant_rates = approach_global.behavioral_repr_df_freq_change_rates
    list_of_windows_with_one_model_version = [str(v[0]) for v in change_types_collapsed]
    relevant_rates = approach_global.add_change_rates(list_of_windows_with_one_model_version)

    constant_l = approach_global.current_constant_lower
    constant_u = approach_global.current_constant_upper

    # Find ration of df-relations that changed notably from one window to another
    df_affected_ration_list = list()
    rates = pd.DataFrame()
    for change_rate_from_to in relevant_rates:
        rates[change_rate_from_to] = deepcopy(relevant_rates[change_rate_from_to])
        window_batch = change_rate_from_to.split(ColumnNames.change_rate_short.value)
        rates[ColumnNames.weight.value] = approach_global.add_weights(window_batch)
        df_total = rates.count()[ColumnNames.weight.value]
        df_affected = rates[(rates[change_rate_from_to] > constant_u) | (rates[change_rate_from_to] < constant_l)].count()[
            ColumnNames.weight.value]
        #df_affected = rates[(rates.weight > 0.01) & ((rates[change_rate_from_to] > constant_u) | (rates[change_rate_from_to] < constant_l))].count()[
        #    ColumnNames.weight.value]
        #df_affected = rates[(rates.weight > 0.05) & (abs(rates[change_rate_from_to]) > abs(constant_l))].count()[
        #    ColumnNames.weight.value]
        df_affected_ration = round(df_affected / df_total * 100, 2)
        df_affected_ration_list.append(df_affected_ration)

    for i, df_ar in enumerate(df_affected_ration_list):
        threshold = config.INCREMENTAL_DRIFT_PAR
        if i+1 < len(df_affected_ration_list) and df_ar < threshold and df_affected_ration_list[i+1] < threshold:
            change_types_collapsed[i].append(DriftType.complex_incremental.value)
        elif i-1 >= 0 and df_ar < threshold and change_types_collapsed[i-1][-1] == DriftType.complex_incremental.value:
            change_types_collapsed[i].append(DriftType.complex_incremental.value)
        else:
            change_types_collapsed[i].append(DriftType.default.value)


    return change_types_collapsed


def detect_recurring_drifts(approach_global, detected_drift_types, change_types_collapsed):
    list_of_windows_with_one_model_version = [str(v[0]) for v in change_types_collapsed]
    br_sim = approach_global.behavioral_repr_similarity_df
    br_sim = br_sim.loc[list_of_windows_with_one_model_version, list_of_windows_with_one_model_version]
    #approach_global.plot_behavioral_sim_as_heatmap(br_sim)

    output = defaultdict(set)
    for window_1, similarities in br_sim.iterrows():
        for window_2, sim_w1_to_w2 in similarities.items():
            if sim_w1_to_w2 > config.RECURRING_DRIFT_PAR / 100:
                output[str(window_1)].add(window_2)

    unique_widow_sim_clusters = set()
    for key, value in output.items():
        unique_widow_sim_clusters.add(tuple(value))

    for i, window in enumerate(list(approach_global.behavioral_repr_df.keys())[1:]):
        for t in unique_widow_sim_clusters:
            if window in t and len(t) > 1:
                detected_drift_types[i] = DriftType.complex_recurring.value

    return detected_drift_types
