import pandas as pd
import pm4py.objects.log.obj
from package import configurations as config, utilities as util
from package.axillary_classes import ColumnNames, EventAttributeNames, ResultsData, ChangeType, \
    DriftType, TrendTypes, RelationChangeType
from collections import defaultdict, Counter
import os
import pickle
from pm4py.objects.log.importer.xes import importer as xes_importer
from evaluation_paper.data_collection.noise import insert_noise
from pm4py.algo.filtering.log.attributes import attributes_filter
import numpy as np
from copy import deepcopy
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
from cdrift.approaches import earthmover
import ast


class ApproachGlobal:

    def __init__(self, path_to_log, log_change_moments: list):
        log_name = os.path.basename(os.path.normpath(path_to_log))
        change_moments = [pd.to_datetime(x) for x in log_change_moments]
        self.log_name = log_name
        self.path_to_log = path_to_log
        self.log_change_index = list
        self.cp_detection_approach = 'gold_standard'
        self.log_change_moments = change_moments
        self.event_log = pm4py.objects.log.obj.EventLog()
        self.event_windows_timeframe = list
        self.event_windows_ids = list
        self.behavioral_repr_dict = dict
        self.event_windows_interim_timeframe = list
        self.event_windows_interim_ids = list
        self.behavioral_repr_interim_dict = dict
        self.behavioral_repr_df = pd.DataFrame()
        self.behavioral_repr_df_freq = pd.DataFrame()
        self.behavioral_repr_df_freq_change_rates = pd.DataFrame()
        self.behavioral_repr_similarity_df = pd.DataFrame()
        self.behavioral_repr_similarity_df_all = dict

        self.current_constant_lower = float
        self.current_constant_upper = float
        self.detection_results = pd.DataFrame()

    def preprocessing(self):

        self.calc_timeframe_for_event_windows()
        self.calc_behavioral_representation()
        self.calc_behavioral_repr_from_dict_to_df()
        self.calc_behavioral_repr_df_freq()
        self.add_change_rates_new()
        self.calc_behavioral_similarity()
        self.calculation_constant_trend_parameter()
        self.initialize_detection_results()
        # Save approach global
        self.save_approach_object()

        return None


    def add_noise(self, noisy_trace_prob, noisy_event_prob):

        if noisy_trace_prob > 0:
            self.event_log = insert_noise(self.event_log, noisy_trace_prob, noisy_event_prob)

        return None


    @staticmethod
    def plotPvals(sig, cp, known_cp):
        fig = plt.figure(figsize=(10, 4))
        plt.plot(sig)
        for c in cp:
            plt.axvline(x=c, color="red", alpha=0.5)
        for c in known_cp:
            plt.axvline(x=c, color="grey", alpha=0.3)
        plt.show()

    def approach_earthmover(self):
        # TODO: check how to set up window size!!!
        WINDOW_SIZE = 100
        traces = earthmover.extractTraces(self.event_log)
        em_dists = earthmover.calculateDistSeries(traces, WINDOW_SIZE)
        change_points_detected = earthmover.visualInspection(em_dists, trim=WINDOW_SIZE)

        # change_points_actual = self.detection_results.change_index.tolist()
        # f1 = cdrift_evaluation.F1_Score(detected=change_points_detected, known=change_points_actual, lag=200)
        # self.plotPvals(em_dists, change_points_detected, change_points_actual)

        return change_points_detected

    def change_point_detection(self):

        change_points_detected = self.log_change_moments
        if not change_points_detected:
            try:
                if config.CP_DETECTION_APPROACH != 'EMD':
                    pass
                else:
                    self.cp_detection_approach = config.CP_DETECTION_APPROACH
                    change_points_detected = self.approach_earthmover()
            except:
                print(f"Change point detection failed: {config.CP_DETECTION_APPROACH} approach")
                change_points_detected = []

            self.log_change_index = change_points_detected
            self.log_change_moments = [self.event_log[i][0][EventAttributeNames.timestamp.value] for i in
                                       change_points_detected]
        #else:
        #    config.CP_DETECTION_APPROACH = 'gold_standard'
        return None

    def change_type_detection(self):

        windows = self.event_windows_ids
        change_type_predicted = []

        if len(windows) < 2:
            # If there is only one window, then there is no drifts
            # TODO: make sure the code runs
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
                # TODO: check if the final decision is correct (only sudden drift possible)
                if decision_moment == len(windows_batches):
                    change_type_predicted.append(ChangeType.sudden.value)
                    continue
                batch = windows_batches[decision_moment]
                gradual_change = self.decide_on_change_type(batch)

                if gradual_change:
                    change_type_predicted.append(ChangeType.gradual_start.value)
                else:
                    change_type_predicted.append(ChangeType.sudden.value)

        self.detection_results[ColumnNames.change_type.value] = change_type_predicted

        return None

    def decide_on_change_type(self, batch):

        # get frequencies for a batch
        data = deepcopy(self.behavioral_repr_df[batch].copy())
        data = data.loc[~(data == 0).all(axis=1)]
        # get freq in percent
        percent_batch = self.behavioral_repr_df_freq[batch]
        new_column_names = [v + ColumnNames.percent.value for v in percent_batch.columns.tolist()]
        percent_batch.set_axis(new_column_names, axis='columns', inplace=True)
        data = pd.merge(data, percent_batch, left_index=True, right_index=True)
        # add weights
        temp = data.filter(regex=ColumnNames.percent.value)
        data[ColumnNames.weight.value] = round((temp / temp.sum().sum() * 100).sum(axis=1), 2)
        # Add noise indicator
        temp = data.filter(regex=ColumnNames.weight.value)
        temp.sort_values(by=[ColumnNames.weight.value], ascending=True, inplace=True)
        temp[ColumnNames.cumsum_weight.value] = temp[ColumnNames.weight.value].cumsum()
        temp[ColumnNames.noise.value] = (temp[ColumnNames.cumsum_weight.value] <= config.PAR_NOISE)
        data = pd.merge(data, temp[ColumnNames.noise.value], left_index=True, right_index=True)
        # add change rates
        temp_columns = [value for value in self.behavioral_repr_df_freq_change_rates.columns if
                        value.split(ColumnNames.change_rate_short.value)[0] in batch and
                        value.split(ColumnNames.change_rate_short.value)[-1] in batch]
        data = pd.merge(data, self.behavioral_repr_df_freq_change_rates[temp_columns], left_index=True,
                        right_index=True)

        data = self.add_change_trends(data)
        data = self.add_change_trend_types_detected(data)
        # br_df_batch = add_change_types_actual(br_df_batch, approach_global, batch)
        gradual_change_decision = self.decide_if_gradual_change_type(data, option='weight')

        return gradual_change_decision

    def decide_if_gradual_change_type(self, data, option: str = None):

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

    def add_change_trend_types_detected(self, data):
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

    def add_change_rates(br_df_batch):

        br_df_batch_rel = deepcopy(br_df_batch.filter(regex=ColumnNames.percent.value))

        for i_column, column in enumerate(br_df_batch_rel):
            if i_column > 0:
                # rate = symmetric_change_rate(br_df_batch_percent.iloc[:,i_column-1], br_df_batch_percent.iloc[:,i_column])
                # rate = br_df_batch_ext.iloc[:,i_column].div(br_df_batch_ext.iloc[:,i_column-1]) * 100 - 100
                # new_column_name = str(i_column) + ColumnNames.change_rate_short.value + str(i_column + 1)
                # br_df_batch_ext[new_column_name] = rate
                column_previous = br_df_batch_rel.iloc[:, i_column - 1].name
                rate = round(br_df_batch_rel[column].div(br_df_batch_rel[column_previous]) * 100 - 100, 2)
                column.replace(ColumnNames.percent.value, '')
                column_previous = column_previous.replace(ColumnNames.percent.value, '')
                new_column_name = column_previous + ColumnNames.change_rate_short.value + column
                br_df_batch_rel[new_column_name] = rate

        br_df_batch_rel.filter(regex=ColumnNames.change_rate_short.value).replace(np.inf, 100.0, inplace=True)
        br_df_batch_rel.filter(regex=ColumnNames.change_rate_short.value).fillna(0, inplace=True)

        br_df_batch = pd.merge(br_df_batch, br_df_batch_rel.filter(regex=ColumnNames.change_rate_short.value),
                               left_index=True, right_index=True)
        return br_df_batch

    def add_change_trends(self, data):
        self.calculation_constant_trend_parameter(alpha=config.CONSTANT_ALPHA)
        constant_lower = self.current_constant_lower
        constant_upper = self.current_constant_upper

        created_column_names_for_trends = set()
        for row, row_data in data.filter(regex=ColumnNames.change_rate_short.value).iterrows():
            for key, rate in row_data.items():
                window_id_1 = key.split(ColumnNames.change_rate_short.value)[0]
                window_id_2 = key.split(ColumnNames.change_rate_short.value)[1]
                new_column_name = window_id_1 + ColumnNames.trend.value + window_id_2
                created_column_names_for_trends.add(new_column_name)
                if data.loc[row, ColumnNames.noise.value]:
                    data.at[row, new_column_name] = TrendTypes.noise.value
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

    def temp_add_true_drift_and_change_types(self):

        condition = config.EVALUATION_INFO.gold_standard.log_name == self.log_name
        actual_drift_type = config.EVALUATION_INFO.gold_standard.loc[condition].drift_type
        self.detection_results['actual_drift_type'] = actual_drift_type.tolist()[0]
        actual_change_type = config.EVALUATION_INFO.gold_standard.loc[condition].change_type
        self.detection_results['actual_change_type'] = actual_change_type.tolist()[0]

        return

    def temp_get_true_change_points(self):

        condition = config.EVALUATION_INFO.change_moments.log_name == self.log_name
        gold_standard = config.EVALUATION_INFO.change_moments.loc[condition].change_index

        true_change_points = [ast.literal_eval(v) for v in gold_standard.values.tolist()]
        true_change_points = sum(true_change_points, [])
        true_change_points.sort()
        true_change_points = list(dict.fromkeys(true_change_points))
        self.detection_results[ResultsData.change_index.value] = true_change_points
        return true_change_points

    def detect_recurring_drifts_new(self):

        # get all windows similarities
        br_sim = deepcopy(self.behavioral_repr_similarity_df)
        # get windows without transition periods
        stable_windows = self.get_windows_without_gradual_transitions_new()
        # focus only on stable periods
        br_sim_stable = br_sim.loc[stable_windows, stable_windows]
        # self.plot_behavioral_sim_as_heatmap(br_sim_stable)

        # get window similarity pairs along with the cell values of the dataframe as a list of tuples
        # w_sim_pairs = [(row, col, br_sim_stable.loc[row, col]) for row in br_sim_stable.index for col in br_sim_stable.columns]
        w_sim_pairs = [(row, col, br_sim_stable.iloc[row, col]) for row in range(br_sim_stable.shape[0]) for col in
                       range(br_sim_stable.shape[1])]
        # Sort window similarity pairs based on the similarity values
        w_sim_pairs = sorted(w_sim_pairs, key=lambda idx: idx[2], reverse=True)
        # focus on unique pairs and keep only though that have at leas one stable window inbetween
        w_sim_pairs = [idx for idx in w_sim_pairs if int(idx[0]) + 1 < int(idx[1])]
        # keep only those pairs which similarity is above a threshold
        w_sim_pairs = [idx for idx in w_sim_pairs if idx[2] > config.RECURRING_DRIFT_PAR / 100]
        # rename windows index to window name
        w_sim_pairs = [(br_sim_stable.columns[pair[0]], br_sim_stable.columns[pair[1]], pair[2]) for pair in
                       w_sim_pairs]

        # Print the sorted indices and corresponding cell values
        # for idx in w_sim_pairs:
        #    row, col, value = idx
        #    print(f"Window {row} similar to window {col}: {round(value, 2)}")

        # joint all recurring periods together
        recurring_stable_periods = {int(pair[i]) for pair in w_sim_pairs for i in range(len(pair) - 1)}

        # Assign recurring drift type to the relevant change points
        detection_results = deepcopy(self.detection_results)
        if recurring_stable_periods and len(recurring_stable_periods) > 1:
            for window in recurring_stable_periods:
                index = detection_results[detection_results.window_after == int(window)].index.tolist()
                if index:
                    detection_results.loc[index[0], ResultsData.drift_type.value] = DriftType.complex_recurring.value

        # Expand detected drift type for gradual end change moments
        for i, row in detection_results.iterrows():
            if row.change_type == ChangeType.gradual_end.value and row.drift_type == DriftType.complex_recurring.value:
                detection_results.loc[i - 1, ResultsData.drift_type.value] = row.drift_type

        # Make sure that there are not incremental drifts of length 1
        drifts = detection_results.drift_type.tolist()
        drifts_update = [DriftType.default.value if drifts[i] == DriftType.complex_incremental.value and (
                    i == 0 or drifts[i - 1] != DriftType.complex_incremental.value) and (
                    i == len(drifts) - 1 or drifts[i + 1] != DriftType.complex_incremental.value) else drifts[i] for i in range(len(drifts))]

        detection_results.drift_type = drifts_update

        self.detection_results = detection_results

        return None


    def detect_recurring_drifts(self):

        relevant_windows = self.get_windows_without_gradual_transitions()
        # relevant_windows = self.get_windows_without_gradual_transitions()
        br_sim = self.behavioral_repr_similarity_df.loc[relevant_windows, relevant_windows]
        # self.plot_behavioral_sim_as_heatmap(br_sim)
        # self.plot_behavioral_sim_as_heatmap(self.behavioral_repr_similarity_df)
        br_sim = self.behavioral_repr_similarity_df

        output = defaultdict(set)
        for i_1, value_1 in enumerate(br_sim.iterrows()):
            window_1, similarities = value_1
            for i_2, value_2 in enumerate(similarities.tolist()):
                if i_2 > i_1 + 1 and value_2 > config.RECURRING_DRIFT_PAR / 100:
                    window_2 = similarities[similarities == value_2].index[0]
                    output[str(window_1)].add(window_2)

        # for window_1, similarities in br_sim.iterrows():
        #      for window_2, sim_w1_to_w2 in similarities.items():
        #          if sim_w1_to_w2 > config.RECURRING_DRIFT_PAR:
        #              output[str(window_1)].add(window_2)

        [value.add(key) for key, value in output.items()]
        unique_window_sim_clusters = [value for key, value in output.items()]

        # unique_window_sim_clusters = set()
        # for key, value in output.items():
        #    unique_window_sim_clusters.add(tuple(value))

        # Initialize drift type
        # self.detection_results[ResultsData.drift_type.value] = DriftType.default.value
        # print(f"recurring values: {unique_window_sim_clusters}")

        for values in unique_window_sim_clusters:
            if len(values) > 1:
                for v in values:
                    if v != '1':
                        index = \
                            self.detection_results[self.detection_results.window_after == int(v)].index.values.tolist()[
                                0]
                        self.detection_results.loc[
                            index, ResultsData.drift_type.value] = DriftType.complex_recurring.value
                        # print(self.detection_results.drift_type)

        # Expand detected drift type for gradual end change moments
        for i, row in self.detection_results.iterrows():
            if row.change_type == ChangeType.gradual_end.value:
                self.detection_results.loc[i, ResultsData.drift_type.value] = self.detection_results.loc[
                    i - 1, ResultsData.drift_type.value]

        return None

    def simple_drifts(self):
        # print(self.detection_results)
        for i, row in self.detection_results.iterrows():
            if row.drift_type == DriftType.default.value:
                if row.change_type == ChangeType.sudden.value:
                    self.detection_results.loc[i, ResultsData.drift_type.value] = DriftType.simple_sudden.value
                else:
                    self.detection_results.loc[i, ResultsData.drift_type.value] = DriftType.simple_gradual.value

        # print(self.detection_results)

        return None

    def get_windows_without_gradual_transitions_new(self):

        # Get all relevant windows without gradual transition periods
        relevant_windows = set()
        for i, row in self.detection_results.iterrows():
            if row.change_type == ChangeType.sudden.value:
                relevant_windows.add(row.window_before)
                relevant_windows.add(row.window_after)
            elif row.change_type == ChangeType.gradual_start.value:
                relevant_windows.add(row.window_before)
            elif row.change_type == ChangeType.gradual_end.value:
                relevant_windows.add(row.window_after)
            else:
                pass

        relevant_windows = list(relevant_windows)
        relevant_windows.sort()
        relevant_windows = [str(v) for v in relevant_windows]
        return relevant_windows

    def get_all_possible_pairs_for_incremental_drift(self):

        # Build all group of at leas 3 windows that follow each other (ignoring transition periods)
        relevant_windows_pairs = []
        for group_size in range(3, len(self.event_windows_ids) + 1):
            all_n_groups = util.get_batches_of_size_n(relevant_windows_indices, group_size)
            for group in all_n_groups:
                test = []
                for i, v in enumerate(group):
                    if i + 1 < len(group):
                        if v + 1 == group[i + 1]:
                            test.append(True)
                        else:
                            test.append(False)
                if any(test):
                    relevant_windows_pairs.append([relevant_windows[j] for j in group])

        relevant_windows_pairs = [v for v in relevant_windows_pairs if len(v) > 2]

        return relevant_windows_pairs

    def get_windows_without_recurring_windows_new(self):

        # Get all relevant windows without gradual transition periods
        relevant_windows = set()
        for i, row in self.detection_results.iterrows():
            if row.drift_type != DriftType.complex_recurring.value:
                if row.change_type == ChangeType.sudden.value:
                    relevant_windows.add(row.window_before)
                    relevant_windows.add(row.window_after)
                elif row.change_type == ChangeType.gradual_start.value:
                    relevant_windows.add(row.window_before)
                elif row.change_type == ChangeType.gradual_end.value:
                    relevant_windows.add(row.window_after)
                else:
                    pass
            else:
                continue

        relevant_windows = list(relevant_windows)
        relevant_windows.sort()
        relevant_windows_indices = list(range(len(relevant_windows)))

        # Identify windows after a gradual drift type and remove them from relevant windows
        condition = (self.detection_results.drift_type == DriftType.complex_recurring.value)
        recurring_windows = self.detection_results.loc[condition].window_after.tolist()

        if recurring_windows:
            for i, w in enumerate(relevant_windows):
                if w in recurring_windows:
                    w_i = relevant_windows.index(w)
                    relevant_windows_indices.remove(w_i)

        # Build all group of at leas 3 windows that follow each other (ignoring transition periods)
        relevant_windows_pairs = []
        for n_group in range(3, len(relevant_windows_indices) + 1):
            all_n_groups = util.get_batches_of_size_n(relevant_windows_indices, n_group)
            for group in all_n_groups:
                test = []
                for i, v in enumerate(group):
                    if i + 1 < len(group):
                        if v + 1 == group[i + 1]:
                            test.append(True)
                        else:
                            test.append(False)
                if any(test):
                    relevant_windows_pairs.append([relevant_windows[j] for j in group])

        relevant_windows_pairs = [v for v in relevant_windows_pairs if len(v) > 2]

        return relevant_windows_pairs

    def get_windows_without_recurring_windows(self):
        #
        # # Get all relevant windows without gradual transition periods
        # relevant_windows = set()
        # for i, row in self.detection_results.iterrows():
        #     if row.drift_type != DriftType.complex_recurring.value:
        #         if row.change_type == ChangeType.sudden.value:
        #             relevant_windows.add(row.window_before)
        #             relevant_windows.add(row.window_after)
        #         elif row.change_type == ChangeType.gradual_start.value:
        #             relevant_windows.add(row.window_before)
        #         elif row.change_type == ChangeType.gradual_end.value:
        #             relevant_windows.add(row.window_after)
        #         else:
        #             pass
        #     else:
        #         continue
        #
        # relevant_windows = list(relevant_windows)
        # relevant_windows.sort()
        # relevant_windows_indices = list(range(len(relevant_windows)))
        #
        # # Identify windows after a gradual drift type and remove them from relevant windows
        # condition = (self.detection_results.drift_type == DriftType.complex_recurring.value)
        # recurring_windows = self.detection_results.loc[condition].window_after.tolist()
        # #recurring_windows = [3, 6]
        #
        # if recurring_windows:
        #     for i, w in enumerate(relevant_windows):
        #         if w in recurring_windows:
        #             #relevant_windows.remove(w)
        #             w_i = relevant_windows.index(w)
        #             relevant_windows_indices.remove(w_i)
        #
        # # Build all group of at leas 3 windows that follow each other (ignoring transition periods)
        # relevant_windows_pairs = []
        # for n_group in range(3, len(relevant_windows_indices)+1):
        #     all_n_groups = util.get_batches_of_size_n(relevant_windows_indices, n_group)
        #     #print(all_n_groups)
        #     for group in all_n_groups:
        #         test = []
        #         for i, v in enumerate(group):
        #             if i+1 < len(group):
        #                 if v + 1 == group[i+1]:
        #                     test.append(True)
        #                 else:
        #                     test.append(False)
        #         if any(test):
        #             relevant_windows_pairs.append([relevant_windows[j] for j in group])
        # all_windows_pairs = [v for v in all_windows_pairs if len(v) > 2]

        condition = (self.detection_results.drift_type != DriftType.complex_recurring.value)

        relevant_changes = self.detection_results.loc[condition].change_id.tolist()
        relevant_changes.insert(0, 0)
        relevant_windows = [c + 1 for c in relevant_changes]

        if len(relevant_changes) > 2:
            all_windows_pairs = []
            all_windows_pairs.append([relevant_windows[0]])
            for i, value in enumerate(relevant_windows):
                if i + 1 < len(relevant_windows):
                    next_value = relevant_windows[i + 1]
                    if next_value == value + 1:
                        all_windows_pairs[-1].append(next_value)
                    else:
                        all_windows_pairs.append([next_value])

            condition1 = (self.detection_results.change_type != ChangeType.gradual_end.value)
            windows_out_of_scope = self.detection_results.loc[condition1].change_id.tolist()
            windows_out_of_scope = [c + 1 for c in windows_out_of_scope]

            # Remove windows that are associated to gradual end
            relevant_windows_pairs = []
            for group in all_windows_pairs:
                for w in windows_out_of_scope:
                    if w in group:
                        group.remove(w)
                        relevant_windows_pairs.append(group)

            # Remove pairs that have less than 2 windows in a row
            all_windows_pairs = [v for v in all_windows_pairs if len(v) > 2]
        else:
            all_windows_pairs = []

        return all_windows_pairs

    def get_windows_without_gradual_transitions(self):

        condition = (self.detection_results.change_type != ChangeType.gradual_end.value)
        list_of_windows_with_one_model_version = self.detection_results.loc[condition].change_id.tolist()
        # list_of_windows_with_one_model_version.append(list_of_windows_with_one_model_version[-1] + 1)
        list_of_windows_with_one_model_version.insert(0, 0)
        list_of_windows_with_one_model_version = [str(v + 1) for v in list_of_windows_with_one_model_version]

        # if last change point is a gradual end, then add last window to the candidates
        if not condition.values[-1]:
            list_of_windows_with_one_model_version.append(self.event_windows_ids[-1])

        return list_of_windows_with_one_model_version

    def get_affected_df_ratio(self, relevant_windows):

        relevant_rates = self.add_change_rates(relevant_windows)

        constant_l = self.current_constant_lower
        constant_u = self.current_constant_upper

        # Find ration of df-relations that changed notably from one window to another
        df_affected_ration_list = list()
        rates = pd.DataFrame()
        for change_rate_from_to in relevant_rates:
            rates[change_rate_from_to] = deepcopy(relevant_rates[change_rate_from_to])
            window_batch = change_rate_from_to.split(ColumnNames.change_rate_short.value)
            rates[ColumnNames.weight.value] = self.add_weights(window_batch)
            df_total = rates.count()[ColumnNames.weight.value]
            df_affected = \
                rates[(rates[change_rate_from_to] > constant_u) | (rates[change_rate_from_to] < constant_l)].count()[
                    ColumnNames.weight.value]
            df_affected_ration = round(df_affected / df_total * 100, 2)
            df_affected_ration_list.append(df_affected_ration)

        threshold = config.INCREMENTAL_DRIFT_PAR
        # print(f"used incremental threshold: {threshold}")
        # print(f"calc affected ratio list: {df_affected_ration_list}")

        result = []
        n_max = len(df_affected_ration_list)
        for i, v in enumerate(df_affected_ration_list):
            window_id = relevant_windows[i]
            if i + 1 < n_max and v < threshold and df_affected_ration_list[i + 1] < threshold:
                result.append([window_id, v, 'incremental'])
            elif i - 1 >= 0 and v < threshold and df_affected_ration_list[i - 1] < threshold:
                result.append([window_id, v, 'incremental'])
            else:
                result.append([window_id, v, 'other'])

        return result

    def detect_incremental_drifts_new(self):

        detection_results = deepcopy(self.detection_results)

        # get similarity value between two windows for each change point as a sequence
        all_sim_values_sequence = np.diag(self.behavioral_repr_similarity_df, 1)
        change_id_window_sim_pairs = [(i + 1, v) for i, v in enumerate(all_sim_values_sequence)]

        # all_sim_values_sequence = self.get_affected_df_ratio(self.event_windows_ids)
        # change_id_window_sim_pairs = [(value[0], value[1]) for value in all_sim_values_sequence]

        # create change_id and window similarity pairs
        all_batches = []
        for group_size in range(2, len(change_id_window_sim_pairs) + 1):
            all_n_groups = util.get_batches_of_size_n(change_id_window_sim_pairs, group_size)
            all_batches.extend(all_n_groups)

        all_batches_candidates = []
        for batch in all_batches:
            if all(v[-1] >= config.INCREMENTAL_DRIFT_PAR / 100 for v in batch):
                # if all(v[-1] < config.INCREMENTAL_DRIFT_PAR for v in batch):
                all_batches_candidates.append(batch)

        # remove batches of size two that are associated to a gradual change
        all_batches_candidates_temp = [batch for batch in all_batches_candidates if not (
                len(batch) == 2 and DriftType.simple_gradual.value in detection_results[
            detection_results[ResultsData.change_id.value] == batch[0][0]].change_type.tolist()[0])]

        if all_batches_candidates_temp:
            for batch in all_batches_candidates_temp:
                for value in batch:
                    index = detection_results[detection_results[ResultsData.change_id.value] == value[0]].index
                    detection_results.loc[index, ResultsData.drift_type.value] = DriftType.complex_incremental.value

        self.detection_results = deepcopy(detection_results)

        return None

    def detect_incremental_drifts(self):

        # print(self.detection_results)
        detection_results = deepcopy(self.detection_results)
        # detection_results[ResultsData.drift_type.value] = DriftType.default.value
        # relevant_windows = self.get_windows_with_gradual_transitions()
        # relevant_window_pairs = self.get_windows_without_recurring_windows()
        relevant_window_pairs = self.get_windows_without_recurring_windows_new()

        if relevant_window_pairs:
            for relevant_windows in relevant_window_pairs:
                output = self.get_affected_df_ratio(relevant_windows)
                output_drift_types = [v[-1] == DriftType.complex_incremental.value for v in output]
                # print(f"Incremental values: {output}")
                if all(output_drift_types):
                    output_windows = [v[0] for v in output]
                    for w in output_windows:
                        row_index = detection_results[ResultsData.change_id.value] == int(w)
                        row_index = detection_results.index[row_index]
                        detection_results.loc[
                            row_index, ResultsData.drift_type.value] = DriftType.complex_incremental.value

                # Expand detected drift type for gradual end change moments
                for i, row in detection_results.iterrows():
                    if row.change_type == ChangeType.gradual_end.value:
                        detection_results.loc[i, ResultsData.drift_type.value] = detection_results.loc[
                            i - 1, ResultsData.drift_type.value]

        # print(detection_results)

        self.detection_results = deepcopy(detection_results)

        return None

    def initialize_detection_results(self):
        # columns=[ResultsData.log_name.value,
        #         ResultsData.change_id.value,
        #         ResultsData.change_moment.value]
        # detection_results = pd.DataFrame(columns=columns)
        detection_results = pd.DataFrame()
        detection_results[ResultsData.change_id.value] = range(1, len(self.log_change_moments) + 1)
        detection_results[ResultsData.log_name.value] = self.log_name

        # detection_results[ResultsData.change_moment.value] = self.log_change_moments.reset_index(drop=True)
        detection_results[ResultsData.change_moment.value] = self.log_change_moments
        detection_results[ResultsData.change_index.value] = self.log_change_index
        detection_results[ResultsData.window_before.value] = range(1, len(detection_results) + 1)
        detection_results[ResultsData.window_after.value] = range(2, len(detection_results) + 2)
        detection_results[ResultsData.drift_type.value] = [DriftType.default.value] * len(detection_results)

        detection_results = detection_results.reset_index(drop=True)
        self.detection_results = detection_results

        return None

    def add_weights(self, windows_batch):
        br_df_weights = self.behavioral_repr_df_freq[windows_batch].copy()
        br_df_weights[ColumnNames.weight.value] = (br_df_weights / br_df_weights.sum().sum() * 100).sum(axis=1)

        return br_df_weights[ColumnNames.weight.value]

    def add_change_rates_new(self):

        temp = deepcopy(self.behavioral_repr_df_freq)

        for i_column, column in enumerate(temp):
            if i_column > 0:
                # rate = symmetric_change_rate(br_df_batch_percent.iloc[:,i_column-1], br_df_batch_percent.iloc[:,i_column])
                # rate = br_df_batch_ext.iloc[:,i_column].div(br_df_batch_ext.iloc[:,i_column-1]) * 100 - 100
                # new_column_name = str(i_column) + ColumnNames.change_rate_short.value + str(i_column + 1)
                # br_df_batch_ext[new_column_name] = rate
                column_previous = temp.iloc[:, i_column - 1].name
                rate = round(temp[column].div(temp[column_previous]) * 100 - 100, 2)
                column.replace(ColumnNames.percent.value, '')
                column_previous = column_previous.replace(ColumnNames.percent.value, '')
                new_column_name = column_previous + ColumnNames.change_rate_short.value + column
                temp[new_column_name] = rate

        temp = temp.filter(regex=ColumnNames.change_rate_short.value)
        temp.replace(np.inf, 100.0, inplace=True)
        temp.fillna(0, inplace=True)

        self.behavioral_repr_df_freq_change_rates = temp

        return None

    def add_change_rates(self, relevant_windows: list = []):

        # br_df_batch_ext = br_df_batch / br_df_batch.sum(axis=0) * 100
        # br_df_batch_ext = br_df_batch_ext.fillna(0)
        # br_df_batch_ext = br_df_batch_ext.loc[~(br_df_batch_ext == 0).all(axis=1)]

        # Select scope
        if relevant_windows:
            relevant_windows_str = [str(v) for v in relevant_windows]
            behavioral_repr_df_freq_scope = deepcopy(self.behavioral_repr_df_freq.loc[:, relevant_windows_str])
        else:
            behavioral_repr_df_freq_scope = deepcopy(self.behavioral_repr_df_freq)

        # Make a copy that will be returned
        br_df_batch_ext = deepcopy(behavioral_repr_df_freq_scope)

        all_windows = list(behavioral_repr_df_freq_scope.columns)
        for window_index, window_id in enumerate(all_windows):
            window_index_column = behavioral_repr_df_freq_scope[str(window_id)]
            if window_index > 0:
                # rate = symmetric_change_rate(br_df_batch_percent.iloc[:,i_column-1], br_df_batch_percent.iloc[:,i_column])
                window_index_column_previous = behavioral_repr_df_freq_scope[all_windows[window_index - 1]]
                rate = window_index_column.div(window_index_column_previous) * 100 - 100
                new_column_name = str(all_windows[window_index - 1]) + ColumnNames.change_rate_short.value + str(
                    window_id)
                # rate = br_df_batch_ext.iloc[:, i_column].div(br_df_batch_ext.iloc[:, i_column - 1]) * 100 - 100
                # new_column_name = str(i_column) + ColumnNames.change_rate_short.value + str(i_column + 1)
                br_df_batch_ext[new_column_name] = rate

        br_df_batch_ext.replace(np.inf, 100.0, inplace=True)
        br_df_batch_ext.fillna(0, inplace=True)
        # self.current_beh_repr_df_freq_change_rate = br_df_batch_ext

        if relevant_windows:
            return br_df_batch_ext.filter(regex=ColumnNames.change_rate_short.value)
        else:
            self.behavioral_repr_df_freq_change_rates = br_df_batch_ext.filter(
                regex=ColumnNames.change_rate_short.value)
            return None

    def calc_behavioral_repr_df_freq(self):
        br_df = self.behavioral_repr_df
        br_df = br_df / br_df.sum(axis=0) * 100
        br_df = br_df.fillna(0)
        br_df = br_df.loc[~(br_df == 0).all(axis=1)]
        self.behavioral_repr_df_freq = br_df

        return None

    def calc_behavioral_repr_from_dict_to_df(self):

        dict_df = pd.DataFrame.from_dict(self.behavioral_repr_dict)
        dict_df.fillna(0, inplace=True)
        # TODO: check how many cells are replaced with 0!
        dict_df[dict_df == 1.0] = 0
        self.behavioral_repr_df = dict_df
        return dict_df

    # def extract_behavioral_window_ids(self):
    #    self.event_windows_ids = [str(k) for k in range(1, len(self.event_windows_timeframe))]
    #    return None

    def calc_behavioral_similarity(self):

        sim_df_euclidean_min_max = util.calculate_euclidean_similarity_min_max_normalization(self.behavioral_repr_df)
        sim_df_euclidean_max = util.calculate_euclidean_similarity_max_normalization(self.behavioral_repr_df)
        sim_df_euclidean_norm = util.calculate_euclidean_similarity_norm_based(self.behavioral_repr_df)
        sim_df_cosine = util.calculate_cosine_similarity(self.behavioral_repr_df)
        sim_df_jaccard = util.calculate_jaccard_similarity(self.behavioral_repr_df)
        sim_df_pearson_corr = util.calculate_pearson_correlation(self.behavioral_repr_df)

        self.behavioral_repr_similarity_df_all = {'sim_df_euclidean_min_max': sim_df_euclidean_min_max,
                                                  'sim_df_euclidean_max': sim_df_euclidean_max,
                                                  'sim_df_euclidean_norm': sim_df_euclidean_norm,
                                                  'sim_df_cosine': sim_df_cosine,
                                                  'sim_df_jaccard': sim_df_jaccard,
                                                  'sim_df_pearson_corr': sim_df_pearson_corr}

        self.behavioral_repr_similarity_df = sim_df_cosine

        return None

    def calculation_constant_trend_parameter(self, alpha=config.CONSTANT_ALPHA):
        data = self.behavioral_repr_df_freq.join(self.behavioral_repr_df_freq_change_rates)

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
                elif (data.loc[index, rate_index_w1] + data.loc[index, rate_index_w2]).sum() < config.PAR_NOISE:
                    continue
                else:
                    all_change_rate_list.append(rate)
        q1 = alpha
        q3 = 100 - alpha

        Q1 = np.percentile(all_change_rate_list, q1, interpolation='midpoint')
        Q3 = np.percentile(all_change_rate_list, q3, interpolation='midpoint')

        self.current_constant_lower = Q1
        self.current_constant_upper = Q3

        return None

    @staticmethod
    def load_approach_object(log_name, change_moments: None, load: bool = config.USE_SAVED_BEHAVIORAL_REPRESENTATION):

        loaded, approach = False, None

        if change_moments:
            approach_option = 'gold_standard'
        else:
            approach_option = config.CP_DETECTION_APPROACH
        noise_level = 't' + str(config.ADD_NOISE_TRACE).split('.')[-1] + '_e' + str(config.ADD_NOISE_EVENT).split('.')[-1]

        if load:
            try:
                file_name = f"{log_name[:-4]}_{approach_option}_{noise_level}"
                file = open(f"{config.DEFAULT_INTERIM_CALC_DIR}/{file_name}.pickle", 'rb')
                approach = pickle.load(file)
                loaded = True
                print(f"Interim data is used ({approach_option})")
            except:
                print(f"Interim data not found ({approach_option})")


        return loaded, approach


    def save_approach_object(self, save: bool = config.SAVE_BEHAVIORAL_REPRESENTATION):

        noise_level = 't' + str(config.ADD_NOISE_TRACE).split('.')[-1] + '_e' + str(config.ADD_NOISE_EVENT).split('.')[-1]

        if save:
            file_name = f"{self.log_name[:-4]}_{self.cp_detection_approach}_{noise_level}"
            print(f"Saved interim data {file_name}")
            with open(f'{config.DEFAULT_INTERIM_CALC_DIR}/{file_name}.pickle', 'wb') as f:
                pickle.dump(self, f)

        return None

    def calc_behavioral_representation_df(self, window_ids, windows_timeframe):
        behavioral_representation = defaultdict(list)
        for key in window_ids:
            behavioral_representation[key] = []

        for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
            trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
            window_indices = [i for i, t in enumerate(windows_timeframe) if t > trace_start_event_time][0]
            # if windows_timeframe[window_indices] == trace_start_event_time:
            #    window_indices += 1
            # window_indices = [i for i, t in enumerate(windows_timeframe) if t >= trace_start_event_time][1]
            # if window_indices != window_indices_new:
            #     print(trace)
            #     print(window_indices)
            #     print(window_indices_new)
            window_id = window_ids[window_indices - 1]
            for event_id, event in enumerate(trace):
                # if event_id > 0:
                #     directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
                #                         trace[event_id][EventAttributeNames.concept_name.value])
                #     behavioral_representation[window_id].append(directly_follows)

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

        for window_id, directly_follows in behavioral_representation.items():
            behavioral_representation[window_id] = Counter(directly_follows)

        return behavioral_representation

    def calc_behavioral_representation(self):

        br_main = self.calc_behavioral_representation_df(self.event_windows_ids, self.event_windows_timeframe)
        self.behavioral_repr_dict = br_main

        return None

    def calc_behavioral_representation_interim(self):

        br_interim = self.calc_behavioral_representation_df(self.event_windows_interim_ids,
                                                            self.event_windows_interim_timeframe)
        self.behavioral_repr_interim_dict = br_interim
        return None

    def calc_behavioral_representation_per_window_full_traces(self):
        behavioral_representation = defaultdict(list)

        for key in self.event_windows_interim_ids:
            behavioral_representation[key] = []

        for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
            trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
            window_indices = [i for i, t in enumerate(self.event_windows_timeframe) if t > trace_start_event_time][0]
            window_id = self.event_windows_ids[window_indices - 1]
            for event_id, event in enumerate(trace):
                if event_id > 0:
                    directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
                                        trace[event_id][EventAttributeNames.concept_name.value])
                    behavioral_representation[window_id].append(directly_follows)
                # if event_id == 0:
                #     directly_follows = (EventAttributeNames.start_event.value,
                #                         trace[event_id][EventAttributeNames.concept_name.value])
                # else:
                #     directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
                #                         trace[event_id][EventAttributeNames.concept_name.value])
                # # Artificial last one
                # if event_id + 1 == len(trace):
                #     directly_follows = (trace[event_id][EventAttributeNames.concept_name.value],
                #                         EventAttributeNames.end_event_name.value)
                # behavioral_representation[window_id].append(directly_follows)

        for window_id, directly_follows in behavioral_representation.items():
            behavioral_representation[window_id] = Counter(directly_follows)

        self.behavioral_repr_dict = behavioral_representation

        return None

    # def calc_behavioral_representation_per_window_full_traces(self):
    #     behavioral_representation = defaultdict(list)
    #     for key in self.behavioral_event_windows_ids:
    #         behavioral_representation[key] = []
    #
    #     for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
    #         trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
    #         window_index = [i for i, t in enumerate(self.event_windows_timeframe) if t >= trace_start_event_time]
    #         if window_index and window_index[0] < len(self.behavioral_event_windows_ids):
    #             window_id_str = self.behavioral_event_windows_ids[window_index[0]]
    #         else:
    #             window_id_str = self.behavioral_event_windows_ids[window_index[0]-1]
    #
    #         for event_id, event in enumerate(trace):
    #             if event_id > 0:
    #                 directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
    #                                     trace[event_id][EventAttributeNames.concept_name.value])
    #
    #                 behavioral_representation[window_id_str].append(directly_follows)
    #
    #     for window_id, directly_follows in behavioral_representation.items():
    #         behavioral_representation[window_id] = Counter(directly_follows)
    #     self.behavioral_repr_dict = behavioral_representation
    #
    #     return None

    #
    # def calc_behavioral_representation_per_window_full_traces(self):
    #     behavioral_representation = defaultdict(list)
    #     for key in self.behavioral_event_windows_ids:
    #         behavioral_representation[key] = []
    #
    #     for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
    #         for event_id, event in enumerate(trace):
    #             if event_id == 0:
    #                 directly_follows = (EventAttributeNames.start_event.value,
    #                                     trace[event_id][EventAttributeNames.concept_name.value])
    #             else:
    #                 directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
    #                                     trace[event_id][EventAttributeNames.concept_name.value])
    #             # Artificial last one
    #             if event_id + 1 == len(trace):
    #                 directly_follows = (trace[event_id][EventAttributeNames.concept_name.value],
    #                                     EventAttributeNames.end_event_name.value)
    #
    #             trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
    #             window_index = [i for i, t in enumerate(self.event_windows_timeframe) if
    #                             t > trace_start_event_time]
    #             if window_index:
    #                 behavioral_representation[str(window_index[0])].append(directly_follows)
    #             # if event_id > 0:
    #             #     directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
    #             #                         trace[event_id][EventAttributeNames.concept_name.value])
    #             #     trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
    #             #     window_index = [i for i, t in enumerate(self.event_windows_timeframe) if
    #             #                     t > trace_start_event_time]
    #             #     if window_index:
    #             #         behavioral_representation[str(window_index[0])].append(directly_follows)
    #
    #     for window_id, directly_follows in behavioral_representation.items():
    #         behavioral_representation[window_id] = Counter(directly_follows)
    #     self.behavioral_repr_dict = behavioral_representation
    #
    #     return None

    # def calc_behavioral_representation_per_window_full_traces(self):
    #     behavioral_representation = defaultdict(list)
    #     for key in self.behavioral_event_windows_ids:
    #         behavioral_representation[key] = []
    #
    #     for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
    #         for event_id, event in enumerate(trace):
    #             # Detect the belongings of the trace to a certain window id
    #             trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
    #             window_index = [i for i, t in enumerate(self.event_windows_timeframe) if t >= trace_start_event_time]
    #             if len(window_index) == 0:
    #                 print("Window id not detected!")
    #                 sys.exit()
    #             else:
    #                 if window_index[0] >= len(self.behavioral_event_windows_ids):
    #                     window_index = self.behavioral_event_windows_ids[-1]
    #                 else:
    #                     window_index = self.behavioral_event_windows_ids[window_index[0]]
    #             # Calculate directly-follows
    #             # Artificial initial one
    #             if event_id == 0:
    #                 directly_follows = (EventAttributeNames.start_event.value,
    #                                     trace[event_id][EventAttributeNames.concept_name.value])
    #             else:
    #                 directly_follows = (trace[event_id - 1][EventAttributeNames.concept_name.value],
    #                                     trace[event_id][EventAttributeNames.concept_name.value])
    #             # Artificial last one
    #             if event_id + 1 == len(trace):
    #                 directly_follows = (trace[event_id][EventAttributeNames.concept_name.value],
    #                                     EventAttributeNames.end_event_name.value)
    #
    #             behavioral_representation[window_index].append(directly_follows)
    #
    #
    #     for window_id, directly_follows in behavioral_representation.items():
    #         behavioral_representation[window_id] = Counter(directly_follows)
    #     self.behavioral_repr_dict = behavioral_representation
    #
    #     return None

    def calc_timeframe_for_event_windows(self):
        # transform dataframe to a list for a given event log
        timeframe_for_event_windows = list(self.log_change_moments)
        timeframe_for_event_windows = [pd.Timestamp(x) for x in timeframe_for_event_windows]

        timestamps_dict = attributes_filter.get_attribute_values(self.event_log,
                                                                 EventAttributeNames.timestamp.value)
        timestamps = list(timestamps_dict.keys())
        timestamps = [x.replace(tzinfo=None) for x in timestamps]

        timeframe_for_event_windows.append(pd.Timestamp(min(timestamps)))
        timeframe_for_event_windows.append(pd.Timestamp(max(timestamps)) + pd.Timedelta(seconds=1))

        timeframe_for_event_windows.sort()
        # event_windows = [x.replace(tzinfo=pytz.UTC) for x in event_windows]
        self.event_windows_timeframe = timeframe_for_event_windows
        self.event_windows_ids = [str(k) for k in range(1, len(self.event_windows_timeframe))]

        return None

    def calc_timeframe_for_event_windows_interim(self, n_splits: int = 1):

        timestamps = self.event_windows_timeframe
        timestamps_batches = util.get_batches_of_size_n(timestamps, 2)
        event_windows_interim_timeframe = []
        event_windows_interim_ids = []
        for i, batch in enumerate(timestamps_batches):
            t1 = batch[0]
            t2 = batch[1]
            if i == 0:
                event_windows_interim_timeframe.append(t1)
                event_windows_interim_ids.append(str(i + 1))
            elif i == len(timestamps_batches) - 1:
                event_windows_interim_timeframe.append(t1)
                event_windows_interim_timeframe.append(t2)
                event_windows_interim_ids.append(self.event_windows_ids[i])

            else:
                # event_windows_interim_timeframe.append(t1)
                t_delta = (t2 - t1) / (n_splits + 1)
                t_interim = t1
                for j in range(n_splits + 1):
                    event_windows_interim_timeframe.append(t_interim)
                    t_interim += t_delta
                    event_windows_interim_ids.append(self.event_windows_ids[i] + '_' + str(j + 1))

        self.event_windows_interim_timeframe = event_windows_interim_timeframe
        self.event_windows_interim_ids = event_windows_interim_ids

        return None

    # def calculate_behavioral_representation(self, use_saved: bool = False, ):

    def print_info(self):

        print('#' * 80)
        print(f'log in progress: {self.log_name}')

        return None

    def load_event_log(self):
        # Save the log name to a global variable
        if self.log_name.endswith('.xes'):
            variant = xes_importer.Variants.ITERPARSE
            parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
            event_log = xes_importer.apply(
                os.path.join(self.path_to_log),
                variant=variant,
                parameters=parameters)
        else:
            raise ValueError("Issue with loading an event log")

        # if config.ADD_NOISE_TO_LOG:
        #     event_log_with_noise = insert_noise(event_log, config.NOISY_TRACE_PROB, config.NOISY_EVENT_PROB)
        #     self.noise = True
        #     self.event_log = event_log_with_noise
        # else:

        self.event_log = event_log

        return None

    # def load_or_calc_behavioral_representation(self):
    #     try:
    #         file = open(f"{config.DEFAULT_INTERIM_CALC_DIR}/{self.log_name[:-4]}.pickle", 'rb')
    #         behavioral_representation = pickle.load(file)
    #         self.behavioral_repr_dict = behavioral_representation
    #         print("Pickle object for behavioral representation is loaded")
    #     except:
    #         print("Pickle object for behavioral representation is not found")
    #         self.load_event_log()
    #         self.calc_behavioral_representation_per_window_full_traces(save=config.SAVE_BEHAVIORAL_REPRESENTATION)
    #         print("Behavioral representation is calculated")
    #
    #     return None

    def plot_behavioral_sim_as_heatmap(self, br_sim: pd.DataFrame):
        if br_sim.empty:
            br_sim = self.behavioral_repr_similarity_df

        sns.heatmap(br_sim, cmap='Blues', linewidths=0.2, annot=True)
        plt.title(f"{self.log_name}")
        plt.show()
        return None

    # def load_event_log_names(self):
    #     loaded_event_logs = {}
    #     for dir_path, dir_names, filenames in os.walk(config.DEFAULT_INPUT_DIR):
    #         for index, filename in enumerate(filenames):
    #             if filename.endswith('.xes') and dir_path == config.DEFAULT_INPUT_DIR and \
    #                     filename in self.log_change_moments['log_name'].values:
    #                 loaded_event_logs[filename] = os.sep.join([dir_path])
    #
    #     if not loaded_event_logs:
    #         raise ValueError("The input directory is empty")
    #
    #     self.loaded_event_logs = loaded_event_logs
    #     return None

    # def load_drift_info(self):
    #     all_drift_info = pd.read_csv(config.EVALUATION_INFO)
    #     self.drift_info_all = all_drift_info
    #     options = ['change_type', 'change_start', 'change_end']
    #     a = all_drift_info.loc[(all_drift_info['drift_sub_attribute'].isin(options))]
    #
    #     b = a.pivot(columns=['drift_sub_attribute'], index=['log_name', 'drift_or_noise_id', 'drift_attribute'], values='value')
    #     b.reset_index(inplace=True)
    #     c = all_drift_info.loc[all_drift_info['drift_attribute'].isin(['drift_type'])]
    #
    #     final = pd.merge(b, c[['log_name', 'drift_or_noise_id', 'value']], on=['log_name', 'drift_or_noise_id'], how='left')
    #     final.rename(columns={'value': 'drift_type',
    #                           'drift_or_noise_id': 'drift_id',
    #                           'drift_attribute': 'change_id'}, inplace=True)
    #     final = final.reindex(['log_name', 'drift_id', 'drift_type', 'change_id', 'change_start', 'change_end', 'change_type'], axis=1)
    #     self.drift_info = final
    #
    #     return None

    # def calc_behavioral_repr_df_freq(self):
    #     br_df = self.behavioral_repr_df
    #     br_df = br_df / br_df.sum(axis=0) * 100
    #     br_df = br_df.fillna(0)
    #     br_df = br_df.loc[~(br_df == 0).all(axis=1)]
    #     return br_df
