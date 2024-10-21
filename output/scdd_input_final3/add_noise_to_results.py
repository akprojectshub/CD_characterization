import pandas as pd
import os

def main(file_path_to_drift_info_file, path_to_folder_with_results):

    #aggregated_data = pd.DataFrame()

    # Load drift info files
    drift_info = pd.read_csv(file_path_to_drift_info_file, sep=";")

    # Extract log name and noise level
    drift_info_ext = drift_info.loc[drift_info['drift_sub_attribute'] == 'noisy_trace_prob', ['log_name', 'value']]

    # Iterate through each file in the folder
    for file_name in os.listdir(path_to_folder_with_results):
        # Check if the file is a CSV file and ends with "_agg.csv"
        if file_name.endswith("_approach.csv"):
            # Read the CSV file into a DataFrame
            file_path = os.path.join(path_to_folder_with_results, file_name)
            df = pd.read_csv(file_path)

            df_ext = pd.merge(df, drift_info_ext, how='left', on="log_name")
            df_ext['value'] = df_ext['value'].fillna(0.0)
            df_ext.drop('eval_noise_level', axis=1, inplace=True)
            df_ext.rename(columns={'value': 'eval_noise_level'}, inplace=True)

            df_ext.to_csv(file_path, index=False)

            # # Add a new column with the file name that indicates approach name
            # if file_name.split("_")[2] == "j" or file_name.split("_")[2] == "graphs":
            #     approach_name = file_name.split("_")[1] + "_" + file_name.split("_")[2]
            # else:
            #     approach_name = file_name.split("_")[1]
            # df_ext['approach'] = approach_name
            #
            # # Append the DataFrame to the aggregated data
            # aggregated_data = aggregated_data.append(df, ignore_index=True)

    # Write the aggregated data to a single CSV file
    #output_file = "ALL_results_aggregated_with_noise.csv"
    #aggregated_data.to_csv(output_file, index=False)


if __name__ == "__main__":
    # Specify file paths
#    file_path_to_drift_info_file = "C:\\Users\\alkraus\\ResearchGit\\scdd\\data\\input\\test\\drift_info.csv"
    file_path_to_drift_info_file = "/work/alexkrau/projects/scdd/data/input/test/drift_info.csv"

    path_to_folder_with_results = os.getcwd()
    main(file_path_to_drift_info_file, path_to_folder_with_results)
