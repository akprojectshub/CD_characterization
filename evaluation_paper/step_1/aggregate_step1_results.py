import os
import pandas as pd
from copy import deepcopy
import matplotlib.pyplot as plt


def aggregate_csv_files(folder_path, output_file):
    # Initialize an empty DataFrame to store the aggregated data
    aggregated_df = pd.DataFrame()

    # Walk through all subfolders and files in the given folder
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith("agg.csv"):
                file_path = os.path.join(root, file)

                # Read the CSV file and concatenate it to the aggregated DataFrame
                try:
                    df = pd.read_csv(file_path)
                    aggregated_df = pd.concat([aggregated_df, df], ignore_index=True)
                except Exception as e:
                    print(f"Error reading file '{file}': {e}")

    # Save the aggregated DataFrame to a new CSV file
    try:
        aggregated_df.to_csv(output_file, index=False)
        print(f"Aggregated data saved to '{output_file}'")
    except Exception as e:
        print(f"Error saving aggregated data: {e}")

    return aggregated_df

def table_formating(aggregated_df):

    print()
    aggregated_df_lag5 = deepcopy(aggregated_df[aggregated_df.lag == 5])
    aggregated_df_formated = aggregated_df_lag5.pivot_table(index='method',
                                                            columns='noise_level',
                                                            values=['Precision', 'Recall', 'F1_score'],
                                                            aggfunc='first')
    aggregated_df_formated.columns = [f"{col[1]} ({col[0]})" for col in aggregated_df_formated.columns]
    # Define the desired order of columns
    desired_order = [
        'without_noise (Precision)', 'without_noise (Recall)', 'without_noise (F1_score)',
        'with_noise_5 (Precision)', 'with_noise_5 (Recall)', 'with_noise_5 (F1_score)',
        'with_noise_10 (Precision)', 'with_noise_10 (Recall)', 'with_noise_10 (F1_score)'
    ]

    # Reorder the columns based on the desired order
    aggregated_df_formated = aggregated_df_formated[desired_order]

    # Reset the index to move "method" back as a regular column
    aggregated_df_formated.reset_index(inplace=True)
    aggregated_df_formated['Avg. F1'] = aggregated_df_formated[
        ['without_noise (F1_score)',
         'with_noise_5 (F1_score)',
         'with_noise_10 (F1_score)']].mean(axis=1)
    aggregated_df_formated = aggregated_df_formated.sort_values(by='Avg. F1', ascending=False)

    aggregated_df_formated.to_csv(output_file.split('.')[0] + '_formated.csv', index=False)

    return None



if __name__ == "__main__":
    # Example usage:
    # Specify the folder path and the output file name
    folder_path = os.getcwd()
    output_file = "step_1_aggregated_evaluation.csv"

    # Call the function to aggregate CSV files
    aggregated_df = aggregate_csv_files(folder_path, output_file)
    table_formating(aggregated_df)
