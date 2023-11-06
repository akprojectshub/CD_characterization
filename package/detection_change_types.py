from copy import deepcopy

import numpy as np
import pandas as pd

from package import utilities as util, configurations as config
from package.classes_axillary import ChangeType, ColumnNames, TrendTypes, RelationChangeType
from package.classes_concept_drift import ChangePoint, ProcessChange
from package.utilities import remove_outliers_iqr


def detection_process_changes(Precalculations, change_type = None):
    if change_type is None:
        change_type = change_type_detection(Precalculations)
    all_change_points = create_change_point_instances(Precalculations, change_type)
    all_process_changes = create_process_change_instances(all_change_points)
    return all_change_points, all_process_changes

def change_type_detection(Precalculations):
    window_ids = Precalculations.window_ids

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
            gradual_change = decide_on_change_type(Precalculations, batch)

            if gradual_change:
                change_type_predicted.append(ChangeType.gradual_start.value)
            else:
                change_type_predicted.append(ChangeType.sudden.value)

    return change_type_predicted


def decide_on_change_type(Precalculations, batch):

    data = deepcopy(Precalculations.behrepr_df[batch])  # get frequencies for a batch
    data = data.loc[~(data == 0).all(axis=1)]  # take relevant frequencies (>0)
    data = add_relative_frequencies(data, Precalculations.behrepr_df_freq[batch])
    data = add_weigths_trace_based(data)
    data = add_noise_indicator(data)
    data = add_change_rates(data, batch, Precalculations.behrepr_df_freq_change_rates)
    data = add_change_trends(data, Precalculations)
    data = add_change_trend_types_detected(data)
    # br_df_batch = add_change_types_actual(br_df_batch, approach_global, batch)
    gradual_change_decision = decide_if_gradual_change_type(data, option='weight')

    return gradual_change_decision


def add_relative_frequencies(data, percent_batch):
    new_column_names = [v + ColumnNames.percent.value for v in percent_batch.columns.tolist()]
    percent_batch.set_axis(new_column_names, axis='columns', inplace=True)
    data = pd.merge(data, percent_batch, left_index=True, right_index=True)

    return data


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
    temp[ColumnNames.noise.value] = (temp[ColumnNames.cumsum_weight.value] <= 0)
    data = pd.merge(data, temp[ColumnNames.noise.value], left_index=True, right_index=True)

    return data


def add_change_rates(data, batch, behrepr_df_freq_change_rates):
    temp_columns = [value for value in behrepr_df_freq_change_rates.columns if
                    value.split(ColumnNames.change_rate_short.value)[0] in batch and
                    value.split(ColumnNames.change_rate_short.value)[-1] in batch]
    data = pd.merge(data, behrepr_df_freq_change_rates[temp_columns], left_index=True,
                    right_index=True)
    return data


def add_change_trends(data, Precalculations):
    constant_lower, constant_upper = calculation_constant_trend_parameter(Precalculations,
                                                                          alpha=config.CONSTANT_ALPHA)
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


def calculation_constant_trend_parameter(Precalculations, alpha=config.CONSTANT_ALPHA):
    data = Precalculations.behrepr_df_freq.join(Precalculations.behrepr_df_freq_change_rates)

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
            elif (data.loc[index, rate_index_w1] + data.loc[index, rate_index_w2]).sum() < 0:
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
        Q1, Q3 = calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA)

    return Q1, Q3


def create_change_point_instances(Precalculations, change_type):
    change_index = Precalculations.change_index
    change_moments = Precalculations.change_moments
    window_ids = Precalculations.window_ids
    fields_zipped = zip(change_index, change_moments, change_type, window_ids[:-1], window_ids[1:])
    all_change_points = [ChangePoint(trace_id, timestamp, type, w_before, w_after) for
                         trace_id, timestamp, type, w_before, w_after in fields_zipped]
    return all_change_points


def create_process_change_instances(all_change_points):
    all_process_changes = []

    for i, change_point in enumerate(all_change_points):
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
