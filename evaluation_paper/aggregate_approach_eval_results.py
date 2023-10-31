import os
import sys

import pandas as pd
from copy import deepcopy

import numpy as np

def aggregate_csv_files(folder_path, postfix):
    # Initialize an empty DataFrame to store the aggregated data
    aggregated_df = pd.DataFrame()

    # Walk through all subfolders and files in the given folder
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(postfix):
                file_path = os.path.join(root, file)

                # Read the CSV file and concatenate it to the aggregated DataFrame
                try:
                    df = pd.read_csv(file_path)
                    aggregated_df = pd.concat([aggregated_df, df], ignore_index=True)
                except Exception as e:
                    print(f"Error reading file '{file}': {e}")

    # Save the aggregated DataFrame to a new CSV file
    # try:
    #     aggregated_df.to_csv(output_file, index=False)
    #     print(f"Aggregated data saved to '{output_file}'")
    # except Exception as e:
    #     print(f"Error saving aggregated data: {e}")

    return aggregated_df

def _weighted_F1(group):
    weighted = (group['F1_score'] * group['FN_TP']).sum() / group['FN_TP'].sum()
    return pd.Series({f'Weighted_F1_score': weighted})

def _weighted_precision(group):
    weighted = (group['Precision'] * group['FN_TP']).sum() / group['FN_TP'].sum()
    return pd.Series({f'Weighted_Precision': weighted})

def _weighted_recall(group):
    weighted = (group['Recall'] * group['FN_TP']).sum() / group['FN_TP'].sum()
    return pd.Series({f'Weighted_Recall': weighted})


def table_formating(aggregated_df, output_file):

    aggregated_df_lag5 = deepcopy(aggregated_df[aggregated_df.lag == 5])
    aggregated_df_formated = aggregated_df_lag5.pivot_table(index='eval_focus',
                                                            columns='noise_level',
                                                            values=['Precision', 'Recall', 'F1_score'],
                                                            aggfunc='first')
    aggregated_df_formated.columns = [f"{col[1]} ({col[0]})" for col in aggregated_df_formated.columns]
    # Define the desired order of columns and reorder the columns based on the desired order
    desired_order = [
        'without_noise (Precision)', 'without_noise (Recall)', 'without_noise (F1_score)',
        'with_noise_5 (Precision)', 'with_noise_5 (Recall)', 'with_noise_5 (F1_score)',
        'with_noise_10 (Precision)', 'with_noise_10 (Recall)', 'with_noise_10 (F1_score)'
    ]
    aggregated_df_formated = aggregated_df_formated[desired_order]

    # Reset the index to move "method" back as a regular column
    aggregated_df_formated.reset_index(inplace=True)
    aggregated_df_formated = aggregated_df_formated.sort_values(by=['eval_focus'], ascending=False)

    # Define the weights

    # grouped = aggregated_df_lag5.groupby(['noise_level'])
    # temp = grouped.apply(_weighted_F1).reset_index()
    # temp = grouped.apply(_weighted_precision).reset_index()
    # temp = grouped.apply(_weighted_recall).reset_index()



    weights = aggregated_df_lag5[['eval_focus','FN_TP']].drop_duplicates().sort_values(by=['eval_focus'], ascending=False)

    # Calculate weighted averages for each column
    weighted_averages = ['weighted']
    for col in aggregated_df_formated.columns[1:]:  # Exclude the 'eval_focus' column
        scope = aggregated_df_formated[['eval_focus', col]]
        data = pd.merge(scope, weights, on='eval_focus', how='left')

        weighted = round(np.dot(data[data.columns[1]], data['FN_TP']) / data['FN_TP'].sum(),4)
        weighted_averages.append(weighted)

    #aggregated_df_formated = pd.concat([aggregated_df_formated, weighted_averages])
    aggregated_df_formated.loc[len(aggregated_df_formated)] = weighted_averages

    aggregated_df_formated.to_csv(output_file.split('.')[0] + '_formated.csv', index=False)

    return None



if __name__ == "__main__":
    # Example usage:
    # Specify the folder path and the output file name
    folder_path = os.getcwd()
    #file_name = "results_process_graphs_3_set_A_evaluated_3_agg.csv"
    file_name = "results_process_graphs_2_3_set_A_evaluated_3_agg.csv"
    #file_name = "results_process_graphs_2_3_set_A_evaluated_2_agg.csv"

    # Call the function to aggregate CSV files
    aggregated_df = aggregate_csv_files(folder_path, file_name)
    table_formating(aggregated_df, file_name)
    sys.exit()
