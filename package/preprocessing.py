import sys
from collections import defaultdict, Counter
from copy import deepcopy

import numpy as np
import pandas as pd
from pm4py.algo.filtering.log.attributes import attributes_filter
from pm4py.objects.log.importer.xes import importer as xes_importer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from package import configurations as config, utilities as util
from package.classes_axillary import EventAttributeNames, ColumnNames


class PreprocessingCalculator:
    def __init__(self, event_log, change_index):
        self.event_log = event_log
        self.change_index = change_index
        self.change_moments = None
        self.window_ids = None
        self.behrepr_df = None
        self.behrepr_df_freq = None
        self.behrepr_df_freq_change_rates = None
        self.behrepr_similarity = None


    def calculate_all_elements(self):
        self.change_moments = self.get_change_moments()
        self.window_ids = self.get_window_ids()
        self.behrepr_df, cases_per_window = self.calc_behavioral_representation_dict()
        self.behrepr_df_freq = self.calc_behavioral_repr_df_freq_case_based(cases_per_window)
        self.behrepr_df_freq_change_rates = self.calc_change_rates()
        self.behrepr_similarity = self.calc_behavioral_similarity()


    def get_change_moments(self):
        change_moments = [self.event_log[int(i)][0][EventAttributeNames.timestamp.value]
                          if 0 <= i < len(self.event_log)
                          else self.event_log[len(self.event_log) - 1][0][EventAttributeNames.timestamp.value]
                          for i in self.change_index]
        # change_moments = [event_log[int(i)][0][EventAttributeNames.timestamp.value] for i in change_index if
        #                  i < len(event_log) and i >= 0]
        return change_moments


    def get_window_ids(self):
        window_ids = [str(i) for i in range(len(self.change_index) + 1)]
        return window_ids


    def calc_behavioral_representation_dict(self):

        windows_timeframe = self.calc_timeframe_for_event_windows()

        cases_per_window = defaultdict(list)
        behavioral_representation = defaultdict(list)
        for key in self.window_ids:
            behavioral_representation[key] = []
            cases_per_window[key] = 0

        for trace_id, trace in tqdm(enumerate(self.event_log), desc='Behavioral representation calc in progress'):
            trace_start_event_time = trace[0][EventAttributeNames.timestamp.value]
            window_indices = [i for i, t in enumerate(windows_timeframe) if t > trace_start_event_time][0]
            window_id = self.window_ids[window_indices - 1]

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


    def calc_behavioral_repr_df_freq_case_based(self, cases_per_window):
        series = pd.Series(cases_per_window)
        cases_per_window_df = pd.DataFrame(series, columns=['cases_per_window'])

        behavioral_repr_df_freq = deepcopy(self.behrepr_df)
        behavioral_repr_df_freq = behavioral_repr_df_freq / cases_per_window_df.T.values * 100
        behavioral_repr_df_freq = behavioral_repr_df_freq.fillna(0)
        behavioral_repr_df_freq = behavioral_repr_df_freq.loc[~(behavioral_repr_df_freq == 0).all(axis=1)]

        return behavioral_repr_df_freq


    def calc_change_rates(self):
        behavioral_repr_df_freq_change_rates = deepcopy(self.behrepr_df_freq)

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


    def calc_behavioral_similarity(self):
        similarities = calculate_cosine_similarity(self.behrepr_df)
        return similarities


    def calc_timeframe_for_event_windows(self):
        # transform dataframe to a list for a given event log
        timeframe_for_event_windows = list(self.change_moments)
        timeframe_for_event_windows = [pd.Timestamp(x) for x in timeframe_for_event_windows]

        timestamps_dict = attributes_filter.get_attribute_values(self.event_log,
                                                                 EventAttributeNames.timestamp.value)
        timestamps = list(timestamps_dict.keys())
        timestamps = [x.replace(tzinfo=None) for x in timestamps]

        timeframe_for_event_windows.append(pd.Timestamp(min(timestamps)))
        timeframe_for_event_windows.append(pd.Timestamp(max(timestamps)) + pd.Timedelta(seconds=1))

        timeframe_for_event_windows.sort()

        return timeframe_for_event_windows


def calculate_cosine_similarity(dataframe):
    data_array = dataframe.values
    similarity_matrix = cosine_similarity(data_array.T)
    similarity_df = pd.DataFrame(similarity_matrix, columns=dataframe.columns, index=dataframe.columns)
    return similarity_df


def load_event_log(path_to_log):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    event_log = xes_importer.apply(path_to_log, variant=variant, parameters=parameters)
    return event_log


def preprocessing_calculation(event_log, change_index):
    Precalculations = PreprocessingCalculator(event_log, change_index)
    Precalculations.calculate_all_elements()
    return Precalculations