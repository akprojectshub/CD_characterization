import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict
from package import configurations as config, utilities as util
import pandas as pd
from copy import deepcopy
from package.axillary_classes import ChangeMomentsInputFile
import os

class EvaluationInfo:

    def __init__(self, path):
        self.evaluation_focus = str()
        self.all_actual = list()
        self.all_detected = list()
        self.report_dict = dict()
        self.report_str = str()
        self.confusion_matrix = np.empty(1)
        self.report_per_log = defaultdict(dict)
        self.drift_info_flat_file = pd.DataFrame()
        self.drift_info = pd.DataFrame()
        self.change_moments = pd.DataFrame()
        self.evaluation_input_path = path
        self.gold_standard = pd.DataFrame()
        self.report_per_log_df = pd.DataFrame()

    def calc_gold_standard(self):
        self.gold_standard = self.change_moments.groupby(['log_name']).agg(
            {'change_type': list, 'drift_type': list}).reset_index()
        # temp = []
        # skep = False
        # for row in self.gold_standard.iterrows():
        #     t = []
        #     for i, value in enumerate(row[1].change_type):
        #         if value == 'gradual_start':
        #             if not skep:
        #                 if i + 1 < len(row[1].change_type) and row[1].change_type[i + 1] == 'gradual_end':
        #                     t.append('gradual')
        #                     skep = True
        #                 else:
        #                     skep = False
        #                     continue
        #             else:
        #                 skep = False
        #                 continue
        #
        #         elif value == 'sudden':
        #             t.append('sudden')
        #         else:
        #             skep = False
        #             continue
        #     temp.append(t)
        # self.gold_standard['change_type_new'] = temp

        # temp = []
        # skep = False
        # for row in self.gold_standard.iterrows():
        #     t = []
        #     for i, value in enumerate(row[1].drift_type):
        #         if value == 'gradual':
        #             if i + 1 < len(row[1].drift_type) and row[1].drift_type[i + 1] == 'gradual' and not skep:
        #                 t.append('gradual')
        #                 skep = True
        #             else:
        #                 skep = False
        #                 continue
        #         else:
        #             t.append('sudden')
        #     temp.append(t)
        # self.gold_standard['drift_type'] = temp

        return None

    def calc_evaluation_results(self, actual, detected, evaluation_focus: str = 'drift_type'):
        self.evaluation_focus = evaluation_focus
        for row_i, row in actual.iterrows():
            log_name = row.log_name
            if log_name in detected.log_name.tolist():
                detected_v = getattr(detected.loc[detected.log_name == log_name], evaluation_focus).values.tolist()
                actual_v = getattr(row, self.evaluation_focus)
                self.add_evaluation_results_per_log(log_name, actual_v, detected_v)
                self.calc_overall_accuracy_of_classification(actual_v, detected_v, log_name=log_name, disp=False)
                #self.print_confusion_matrix(actual_v, detected_v)
                self.update_all_actual_and_predicted_values(actual_v, detected_v)

        self.calc_overall_accuracy_of_classification()
        #self.print_evaluation_report(option)

        return None

    def add_evaluation_results_per_log(self, log_name, actual, predicted):
        report_dict = classification_report(actual,
                                            predicted,
                                            output_dict=True,
                                            digits=2,
                                            zero_division=0)
        c_matrix = confusion_matrix(y_true=actual, y_pred=predicted)

        self.report_per_log[log_name] = {'evaluation': report_dict, 'confusion_matrix': c_matrix}
        return None

    def update_all_actual_and_predicted_values(self, actual, predicted):
        self.all_actual.extend(actual)
        self.all_detected.extend(predicted)

        return None



    def calc_overall_accuracy_of_classification(self, actual=None, detected=None, disp: bool = True, log_name='in total'):
        if not actual or not detected:
            actual = self.all_actual
            detected = self.all_detected

        self.report_dict = classification_report(actual,
                                                 detected,
                                                 output_dict=True,
                                                 digits=2,
                                                 zero_division=0)
        self.report_str = classification_report(actual,
                                                detected,
                                                output_dict=False,
                                                digits=2,
                                                zero_division=0)
        self.confusion_matrix = confusion_matrix(y_true=actual, y_pred=detected)

        if disp:
            print("yes")
            print(f"RESULTS: {log_name}")
            print(self.report_str)
            print("Confusion matrix total")
            print(self.confusion_matrix)

        return None

    def print_evaluation_report(self, option):
        print()
        print(f"TOTAL RESULTS: {option}")
        print("Confusion matrix total")
        print(self.confusion_matrix)
        return None


    def print_confusion_matrix(self, actual, detected):
        print("Confusion matrix interim:")
        print(confusion_matrix(y_true=actual, y_pred=detected))
        return None




    def save_evaluation_results(self, path, file_name):
        flat_file = []
        for log_name, data in self.report_per_log.items():
            for evaluation_attribute, evaluation_data in data.items():
                if evaluation_attribute != 'confusion_matrix':
                    for m, v in evaluation_data.items():
                        if m == 'accuracy':
                            data = [log_name, m, m, v]
                            flat_file.append(data)
                        else:
                            for mm, vv in v.items():
                                data = [log_name, m, mm, vv]
                                flat_file.append(data)
                else:
                    data = [log_name, evaluation_attribute, evaluation_attribute, str(evaluation_data)]
                    flat_file.append(data)

        columns = ['log', 'evaluation', 'evaluation_measure', 'evaluation_value']
        output_df = pd.DataFrame(flat_file, columns=columns)

        output_df = util.add_results_total(output_df, self.report_dict, self.confusion_matrix)
        os.makedirs(path, exist_ok=True)
        output_df.to_csv(f'{path}/{file_name}_results_{self.evaluation_focus}.csv', index=False)

        self.report_per_log_df = output_df

        return None

    @staticmethod
    def print_approach_configuration(path, file_name, save: bool = False):
        print()
        print()
        print("#" * 80)
        print("EMPLOYED APPROACH PARAMETERS:")
        output = defaultdict(dict)
        for attr in vars(config):
            if attr[1] != '_':
                value = getattr(config, attr)
                if isinstance(value, int) or isinstance(value, str) or isinstance(value, float):
                    print(f"-> {attr}: {value}")
                    output[attr] = value
        print("#" * 80)
        print()
        if save:
            output_df = pd.DataFrame.from_dict(output, orient='index', columns=['parameter_value'])
            output_df.index.name = 'parameter'
            os.makedirs(path, exist_ok=True)
            output_df.to_csv(f'{path}/{file_name}_configurations.csv', index=True)

        return None

    def load_drift_info(self, path):
        drift_info_flat_file = pd.read_csv(path)
        self.drift_info_flat_file = drift_info_flat_file
        return None

    def extract_change_moments_from_drift_info(self, n_logs: list = []):

        data = deepcopy(self.drift_info_flat_file)
        # Extract the main data related to timestamps
        change_moments = data.loc[(data['drift_sub_attribute'].isin(['change_start', 'change_end']))]
        # Extract drift and change types
        drift_types = data.loc[data['drift_attribute'].isin(['drift_type'])]
        change_types = data.loc[(data['drift_sub_attribute'].isin(['change_type']))]
        change_index = data.loc[(data['drift_sub_attribute'].isin(['change_trace_index']))]

        # Add drift and change types tot the main data
        change_moments = pd.merge(change_moments,
                                  drift_types[['log_name', 'drift_or_noise_id', 'value']],
                                  on=['log_name', 'drift_or_noise_id'],
                                  how='left')
        change_moments = pd.merge(change_moments,
                                  change_types[['log_name', 'drift_or_noise_id', 'drift_attribute', 'value']],
                                  on=['log_name', 'drift_or_noise_id', 'drift_attribute'],
                                  how='left')

        change_moments.rename(columns={'value': ChangeMomentsInputFile.change_type.value,
                                       'value_y': ChangeMomentsInputFile.drift_type.value,
                                       'value_x': ChangeMomentsInputFile.timestamp.value}, inplace=True)

        change_moments = pd.merge(change_moments,
                                  change_index[['log_name', 'drift_or_noise_id', 'drift_attribute', 'value']],
                                  on=['log_name', 'drift_or_noise_id', 'drift_attribute'],
                                  how='left')
        # Rename and reorder main data
        change_moments.rename(columns={'value': ChangeMomentsInputFile.change_index.value,
                                       'drift_or_noise_id': ChangeMomentsInputFile.drift_id.value,
                                       'drift_attribute': ChangeMomentsInputFile.change_id.value,
                                       'drift_sub_attribute': ChangeMomentsInputFile.change_start_end.value},
                                       inplace=True)




        column_order = [ChangeMomentsInputFile.log_name.value,
                        ChangeMomentsInputFile.drift_id.value,
                        ChangeMomentsInputFile.drift_type.value,
                        ChangeMomentsInputFile.change_id.value,
                        ChangeMomentsInputFile.change_type.value,
                        ChangeMomentsInputFile.timestamp.value,
                        ChangeMomentsInputFile.change_index.value,
                        ChangeMomentsInputFile.change_start_end.value]

        change_moments = change_moments.reindex(column_order, axis=1)
        # Drop duplicates since sudden change types do not have and end timestamp
        change_moments.drop_duplicates(subset=column_order[:-2], inplace=True)

        change_moments.loc[(change_moments[ChangeMomentsInputFile.change_type.value] == 'gradual') &
                           (change_moments[ChangeMomentsInputFile.change_start_end.value] == 'change_start'), ChangeMomentsInputFile.change_type.value] = 'gradual_start'
        change_moments.loc[(change_moments[ChangeMomentsInputFile.change_type.value] == 'gradual') &
                           (change_moments[
                                ChangeMomentsInputFile.change_start_end.value] == 'change_end'), ChangeMomentsInputFile.change_type.value] = 'gradual_end'
        if len(n_logs) != 0:
            log_names_scope = change_moments.log_name.unique()[n_logs[0]:n_logs[-1]]
            change_moments = change_moments.loc[change_moments.log_name.isin(log_names_scope)]

        self.change_moments = change_moments

        return change_moments
