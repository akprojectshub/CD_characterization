import csv
import os.path

import pandas as pd
from collections import defaultdict


def safely_parse_list(value):
    """Safely parse list-like strings by removing any invalid characters."""
    if value.startswith('[') and value.endswith(']'):
        cleaned_value = value.strip('[]').strip()
        if not cleaned_value:
            return []
        return [element.strip() for element in cleaned_value.split(',')]
    return []


def detect_change_patterns(file_path):
    """Detect change patterns from the CSV file."""
    activity_counts = defaultdict(lambda: {
        'log_name': str(), 'drift_id': int(), 'change_id': int(),
        'moved': 0, 'added': 0, 'deleted': 0
    })

    with open(file_path, mode='r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            log_name = row['log_name']
            drift_id = row['drift_or_noise_id']
            attribute = row['drift_attribute']
            sub_attribute = row['drift_sub_attribute']
            value = row['value']

            target_values = ['activities_deleted', 'activities_added', 'activities_moved']
            if attribute.startswith('change_info_') and sub_attribute in target_values:
                key = (log_name, drift_id, attribute)

                activity_counts[key]['log_name'] = log_name
                activity_counts[key]['drift_id'] = drift_id.split('_')[-1]
                activity_counts[key]['change_id'] = attribute.split('_')[-1]

                if sub_attribute == 'activities_deleted':
                    activity_counts[key]['deleted'] += len(safely_parse_list(value))
                elif sub_attribute == 'activities_added':
                    activity_counts[key]['added'] += len(safely_parse_list(value))
                elif sub_attribute == 'activities_moved':
                    activity_counts[key]['moved'] += len(safely_parse_list(value))

    df = pd.DataFrame(activity_counts.values())
    return df


def assign_category(row):
    """Assign a category based on the pattern of changes."""
    if row['added'] > 0 and row['moved'] == 0 and row['deleted'] == 0:
        return 'only_added'
    elif row['moved'] > 0 and row['added'] == 0 and row['deleted'] == 0:
        return 'only_moved'
    elif row['deleted'] > 0 and row['added'] == 0 and row['moved'] == 0:
        return 'only_deleted'
    elif row['deleted'] > 0 and row['added'] > 0 and row['moved'] == 0:
        return 'deleted_and_added'
    elif row['deleted'] > 0 and row['added'] == 0 and row['moved'] > 0:
        return 'deleted_and_moved'
    elif row['deleted'] == 0 and row['added'] > 0 and row['moved'] > 0:
        return 'added_and_moved'
    else:
        return 'other'


def generate_change_patterns_csv(file_path, output_file="change_patterns.csv"):
    try:
        df = pd.read_csv(f"{os.path.dirname(file_path)}/{output_file}")
    except:
        """Detect change patterns from the given CSV file and generate an output CSV."""
        df = detect_change_patterns(file_path)
        #df = df.sort_values(by=df.columns[:3].tolist())
        df['change_pattern'] = df.apply(assign_category, axis=1)
        df = df.groupby('log_name').agg({'change_pattern': list})
        df.to_csv(f"{os.path.dirname(file_path)}/{output_file}", index=True)
    return df
