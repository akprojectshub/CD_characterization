
from pm4py.objects.process_tree.utils.generic import parse
from copy import deepcopy
from package import utilities as util, configurations as config
from package.axillary_classes import ChangeType, ColumnNames, TrendTypes, RelationChangeType
from package.utilities import add_change_rates_change_type, calculation_constant_trend_parameter
import pandas as pd
import pm4py


def change_type_prediction_new(approach_global):
    windows = list(approach_global.behavioral_repr_dict.keys())
    windows_batches = util.get_batches_of_size_n(windows, n=3)
    output = pd.DataFrame()
    for i, batch in enumerate(windows_batches):
        agg_decision = decide_on_change_type_temp(approach_global, batch)
        main = {'decision': i+1, 'windows': batch}
        data_values = [round(elem, 2) for elem in agg_decision.values.tolist()]
        res = dict(zip(agg_decision.index.values.tolist(), data_values))
        data = main | res
        output = output.append(data, ignore_index=True)

    final_row = {'decision': len(output)+1, 'windows': batch[1:]}
    data_values = [0.0 for elem in agg_decision.values.tolist()]
    res = dict(zip(agg_decision.index.values.tolist(), data_values))
    final_row = final_row | res
    output = output.append(final_row, ignore_index=True)

    current_change_type_detected = change_type_detection(approach_global)
    output['current_change_types'] = current_change_type_detected

    actual = config.EVALUATION_INFO.change_moments
    actual_change_type = getattr(actual.loc[actual.log_name == approach_global.log_name], 'change_type').values.tolist()
    output['actual_change_types'] = actual_change_type

    output['likelihood_sudden'] = round(output.sudden.div(output.sudden + output.gradual)*100,2)
    output['likelihood_gradual'] = round(output.gradual.div(output.sudden + output.gradual)*100,2)


    # Reverse analysis
    windows.reverse()
    windows_batches = util.get_batches_of_size_n(windows, n=3)
    output_reverse = pd.DataFrame()
    for i, batch in enumerate(windows_batches):
        agg_decision = decide_on_change_type_temp(approach_global, batch)
        main = {'decision': len(windows_batches) + 1 - i, 'windows': batch}
        data_values = [round(elem, 2) for elem in agg_decision.values.tolist()]
        res = dict(zip(agg_decision.index.values.tolist(), data_values))
        data = main | res
        output_reverse = output_reverse.append(data, ignore_index=True)

    final_row = {'decision': 1, 'windows': batch[1:]}
    data_values = [0.0 for elem in agg_decision.values.tolist()]
    res = dict(zip(agg_decision.index.values.tolist(), data_values))
    final_row = final_row | res
    output_reverse = output_reverse.append(final_row, ignore_index=True)

    output_reverse['likelihood_sudden'] = round(output_reverse.sudden.div(output_reverse.sudden + output_reverse.gradual) * 100, 2)
    output_reverse['likelihood_gradual'] = round(output_reverse.gradual.div(output_reverse.sudden + output_reverse.gradual) * 100, 2)


    output = pd.merge(output, output_reverse[['decision', 'likelihood_gradual']], on='decision', how='left')
    output = pd.merge(output, output_reverse[['decision', 'likelihood_sudden']], on='decision', how='left')
    return None


def change_type_detection(approach_global):
    # TODO (function improvement): refactor this function #modularity and #intuitive_naming
    windows = list(approach_global.behavioral_repr_dict.keys())
    change_type_predicted = []

    if len(windows) < 2:
        # If there is only one window, then there is no drifts
        TypeError("There are no drifts")
    elif len(windows) == 2:
        # If there are only two windows, then there can be only a sudden drift
        change_type_predicted.append(ChangeType.sudden.value)
    else:
        windows_batches = util.get_batches_of_size_n(windows, n=3)
        for decision_moment in range(len(windows) - 1):
            # If the previous change type was gradual start, then the next one is gradual end
            if len(change_type_predicted) > 0 and change_type_predicted[-1] == ChangeType.gradual_start.value:
                change_type_predicted.append(ChangeType.gradual_end.value)
                continue
            if decision_moment == len(windows_batches):
                change_type_predicted.append(ChangeType.sudden.value)
                continue
            batch = windows_batches[decision_moment]
            gradual_change = decide_on_change_type(approach_global, batch)

            if gradual_change:
                change_type_predicted.append(ChangeType.gradual_start.value)
            else:
                change_type_predicted.append(ChangeType.sudden.value)

    approach_global.detection_results[ColumnNames.change_type.value] = change_type_predicted

    return change_type_predicted


def decide_on_change_type_temp(approach_global, batch):

    br_df_batch = approach_global.behavioral_repr_df[batch].copy()
    br_df_batch = add_change_rates_change_type(br_df_batch)


    br_df_batch = add_weights_change_type(br_df_batch)
    br_df_batch = add_column_with_noise_indicator(br_df_batch)
    br_df_batch = add_change_trends(br_df_batch, approach_global)
    br_df_batch = add_change_types_detected(br_df_batch)
    #br_df_batch = add_change_types_actual(br_df_batch, approach_global, batch)
    change_types_agg = aggregate_by_change_type(br_df_batch, 'weight')

    return change_types_agg


def add_freq_in_percent(data):
    data_copy = deepcopy(data)
    data_copy = round(data_copy / data_copy.sum(axis=0) * 100,2)
    data_copy = data_copy.fillna(0)
    data_copy.set_axis([v + ColumnNames.percent.value for v in data_copy.columns.tolist()], axis='columns', inplace=True)
    data = pd.merge(data, data_copy, left_index=True, right_index=True)

    return data

def decide_on_change_type(approach_global, batch):

    br_df_batch = approach_global.behavioral_repr_df[batch].copy()
    br_df_batch = br_df_batch.loc[~(br_df_batch == 0).all(axis=1)]
    br_df_batch = add_freq_in_percent(br_df_batch)
    br_df_batch = add_weights_change_type(br_df_batch)
    br_df_batch = add_column_with_noise_indicator(br_df_batch)
    br_df_batch = add_change_rates_change_type(br_df_batch)
    br_df_batch = add_change_trends(br_df_batch, approach_global)
    br_df_batch = add_change_types_detected(br_df_batch)
    #br_df_batch = add_change_types_actual(br_df_batch, approach_global, batch)
    change_types_agg = aggregate_by_change_type(br_df_batch, 'weight')
    gradual_change_decision = decide_if_gradual_change_type(change_types_agg)

    return gradual_change_decision


def add_column_with_noise_indicator(br_in_percent):

    br_in_percent_copy = br_in_percent.copy()
    br_in_percent_copy.sort_values(by=['weight'], ascending=True, inplace=True)
    br_in_percent_copy['cumsum_weight'] = br_in_percent_copy['weight'].cumsum()
    br_in_percent['noise'] = (br_in_percent_copy['cumsum_weight'] <= config.PAR_NOISE)

    return br_in_percent


def add_change_trends(br_in_percent, approach_global):
    approach_global.calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA)
    constant_lower = approach_global.current_constant_lower
    constant_upper = approach_global.current_constant_upper

    created_column_names_for_trends = set()
    for row, row_data in br_in_percent.filter(regex=ColumnNames.change_rate_short.value).iterrows():
        for key, rate in row_data.items():
            window_id_1 = key.split(ColumnNames.change_rate_short.value)[0]
            window_id_2 = key.split(ColumnNames.change_rate_short.value)[1]
            new_column_name = window_id_1 + ColumnNames.trend.value + window_id_2
            created_column_names_for_trends.add(new_column_name)
            if br_in_percent.loc[row, ColumnNames.noise.value]:
                br_in_percent.at[row, new_column_name] = TrendTypes.noise.value
            elif constant_upper >= rate > constant_lower:
                br_in_percent.at[row, new_column_name] = TrendTypes.constant.value
            elif br_in_percent.loc[row, key] > 0:
                br_in_percent.at[row, new_column_name] = TrendTypes.increase.value
            elif br_in_percent.loc[row, key] < 0:
                br_in_percent.at[row, new_column_name] = TrendTypes.decrease.value
            else:
                br_in_percent.at[row, new_column_name] = TrendTypes.unknown.value
                ValueError("Unknown type")


        trend_values = list(br_in_percent.loc[row, list(created_column_names_for_trends)].values)
        # Check if there is a single constant trend and if both rates have the same sign -> gradual
        if TrendTypes.constant.value in trend_values and len(set(trend_values)) > 1:
            if all(rate > 0 for rate in row_data.values):
                br_in_percent.loc[row, list(created_column_names_for_trends)] = [TrendTypes.increase.value] * len(
                    trend_values)
            elif all(rate < 0 for rate in row_data.values):
                br_in_percent.loc[row, list(created_column_names_for_trends)] = [TrendTypes.decrease.value] * len(
                    trend_values)
            else:
                pass

    return br_in_percent


def add_weights_change_type(br_df):
    br_df_rel = br_df.filter(regex=ColumnNames.percent.value)
    br_df[ColumnNames.weight.value] = round( (br_df_rel / br_df_rel.sum().sum()  *100) .sum(axis=1),2)
    return br_df


def add_change_types_detected(br_batch_percents):
    new_column_name = ColumnNames.change_type.value
    for row, row_data in br_batch_percents.filter(regex=ColumnNames.trend.value).iterrows():
        row_data_length = len(list(row_data.values))
        if list(row_data.values) == [TrendTypes.constant.value] * row_data_length:
            br_batch_percents.loc[row, new_column_name] = RelationChangeType.none.value
        elif list(row_data.values) == [TrendTypes.noise.value] * row_data_length:
            br_batch_percents.loc[row, new_column_name] = RelationChangeType.none.value
        elif list(row_data.values) == [TrendTypes.increase.value] * row_data_length:
            br_batch_percents.loc[row, new_column_name] = RelationChangeType.gradual.value
        elif list(row_data.values) == [TrendTypes.decrease.value] * row_data_length:
            br_batch_percents.loc[row, new_column_name] = RelationChangeType.gradual.value
        else:
            br_batch_percents.loc[row, new_column_name] = RelationChangeType.sudden.value

    return br_batch_percents


def aggregate_by_change_type(df_in_percent, option: str = None):

    if option == 'weight':
        result = df_in_percent.groupby(ColumnNames.change_type.value).sum(ColumnNames.weight.value)[
            ColumnNames.weight.value]
    else:
        result = df_in_percent.groupby(ColumnNames.change_type.value)[ColumnNames.change_type.value].count()

    for name in RelationChangeType:
        try:
            result.loc[name.value]
        except:
            result.loc[name.value] = 0

    return result


def decide_if_gradual_change_type(br_batch_percents):
    return br_batch_percents.loc[RelationChangeType.gradual.value] > br_batch_percents.loc[
        RelationChangeType.sudden.value]


def calculation_constant_trend_parameter_n_windows(n_windows: int = 0):
    log = util.load_event_log(config.FILE_PATH, config.FILE_NAME)
    timeframe = util.calculate_log_time_split(log, n_windows)
    behavioral_representation = util.calc_behavioral_representation_per_window_full_traces(timeframe, log)
    behavioral_representation_df = util.convert_dict_to_dataframe(behavioral_representation)
    calculation_constant_trend_parameter(behavioral_representation_df)

    return behavioral_representation_df


def cal_affected_directly_follows_for_process_trees(approach_global, main_batch):
    output = {}
    data = config.EVALUATION_INFO.drift_info_flat_file
    data_filtered = data.loc[(data.log_name == approach_global.log_name)]

    # TODO (???): make it work for any main_batch input that can be considered
    all_sub_batch = util.get_batches_of_size_n(main_batch, 2)
    #all_sub_batch = [main_batch[0], main_batch[-1]]
    for index, sub_batch in enumerate(all_sub_batch):
        timestamp_index = int(sub_batch[0]) - 1
        timestamp = approach_global.log_change_moments.tolist()[timestamp_index]

        row = deepcopy(data_filtered.loc[(data_filtered.value == str(timestamp)) & (data_filtered.drift_sub_attribute == 'change_start')])
        if len(row) == 0:
            row = deepcopy(data_filtered.loc[(data_filtered.value == str(timestamp)) & (data_filtered.drift_sub_attribute == 'change_end')])

        change_type = deepcopy(data_filtered.loc[(data_filtered.drift_or_noise_id == row.drift_or_noise_id.values[0]) &
                          (data_filtered.drift_attribute == row.drift_attribute.values[0]) &
                          (data_filtered.drift_sub_attribute == 'change_type')].value).values[0]
        process_tree_before = deepcopy(data_filtered.loc[(data_filtered.drift_or_noise_id == row.drift_or_noise_id.values[0]) &
                          (data_filtered.drift_attribute == row.drift_attribute.values[0]) &
                          (data_filtered.drift_sub_attribute == 'process_tree_before')].value).values[0]
        process_tree_after = deepcopy(data_filtered.loc[(data_filtered.drift_or_noise_id == row.drift_or_noise_id.values[0]) &
                          (data_filtered.drift_attribute == row.drift_attribute.values[0]) &
                          (data_filtered.drift_sub_attribute == 'process_tree_after')].value).values[0]

        tree1 = parse(process_tree_before.replace('*tau*', 'tau'))
        tree2 = parse(process_tree_after.replace('*tau*', 'tau'))
        #pm4py.view_process_tree(tree1, format='png')
        #pm4py.view_process_tree(tree2, format='png')
        key = 'actual_change_type_' + sub_batch[0] + '_' + sub_batch[-1]
        output[key] = util.find_differences_between_process_trees(tree1, tree2, plot_on=False)
        output[key]['change_type'] = change_type

    return output


def add_change_types_actual(br_df, approach_global, batch):

    effected_dfs = cal_affected_directly_follows_for_process_trees(approach_global, [batch[0], str(int(batch[-1])-1)])

    for change in effected_dfs.keys():
        if change.split('_')[-2:][0] == batch[0]:
            relevant_dfs = effected_dfs[change]['all_changes']
            br_df[change] = 'NA'
            br_df.loc[br_df.index.isin(relevant_dfs), change] = effected_dfs[change]['change_type']

    return br_df
