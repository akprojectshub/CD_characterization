# ----------------------------------------------
# Author: Alexander Kraus
# Date: 2023
# Description: This script zips event logs into chunks that can be uploaded to the git repository.
# ----------------------------------------------


import os, sys
import zipfile
from pathlib import Path


def create_zip(input_folder, output_filename, files):
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in files:
            zipf.write(Path(input_folder, file), file)


def split_and_zip(input_folder, main_output_folder, chunk_size):
    folders = [item for item in os.listdir(input_folder) if os.path.isdir(os.path.join(input_folder, item))]

    for subfolder in folders:
        files = os.listdir(Path(input_folder, subfolder))
        files = [file for file in files if file.split('.')[-1] != 'zip']
        sorted_files = sorted(files, key=lambda x: int(x.split('_')[1]))
        chunks = [sorted_files[i:i + chunk_size] for i in range(0, len(sorted_files), chunk_size)]

        for idx, chunk in enumerate(chunks):
            print(f"WIP: folder {subfolder}, chunk {idx + 1}")
            output_filename = Path(main_output_folder, subfolder, f'{subfolder}_part_{idx + 1}.zip')
            create_zip(Path(main_output_folder, subfolder), output_filename, chunk)
            print(f'Created {output_filename}')
            print()


if __name__ == '__main__':
    path_to_logs = Path('datasets_evaluation')
    #path_to_logs = Path('datasets_finetuning', 'version_A')
    #path_to_logs = Path('datasets_finetuning', 'version_B')
    split_and_zip(path_to_logs, path_to_logs, chunk_size=50)
    sys.exit()