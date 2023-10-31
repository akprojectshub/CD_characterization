from package.axillary_classes import DriftType


class ChangePoint:
    last_assigned_id = 0

    def __init__(self, trace_id, timestamp, type, window_id_before, window_id_after, id=None):
        # Increment the last assigned ID
        if id is None:
            ChangePoint.last_assigned_id += 1
            self.id = ChangePoint.last_assigned_id
        else:
            self.id = id

        self.id = ChangePoint.last_assigned_id
        self.trace_id = trace_id
        self.type = type
        self.timestamp = timestamp
        self.window_id_before = window_id_before
        self.window_id_after = window_id_after

    def print_info(self):
        print('|-->')
        print(f"ChangePoint ID: {self.id}")
        print(f"Trace ID: {self.trace_id}")
        print(f"Type: {self.type}")
        print(f"Timestamp: {self.timestamp}")
        print(f"Window ID Before: {self.window_id_before}")
        print(f"Window ID After: {self.window_id_after}")

    def get_field_values_list(self):
        return [self.id, self.trace_id, self.type, self.timestamp]


class ProcessChange:
    valid_change_types = [DriftType.simple_sudden.value,
                          DriftType.simple_sudden.value,
                          DriftType.complex_incremental.value,
                          DriftType.complex_recurring.value]
    last_assigned_id = 0

    def __init__(self, change_type, change_point_start, change_point_end, window_id_before, window_id_after, id=None):
        # Increment the last assigned ID
        if id is None:
            ProcessChange.last_assigned_id += 1
            self.id = ProcessChange.last_assigned_id
        else:
            self.id = id

        self.change_type = change_type
        self.change_start = change_point_start
        self.change_end = change_point_end
        self.window_id_before = window_id_before
        self.window_id_after = window_id_after


    def print_info(self):
        print('|->')
        print(f"ProcessChange ID: {self.id}")
        print(f"Change Type: {self.change_type}")
        print(f"Change Start: {self.change_start}")
        print(f"Change End: {self.change_end}")
        print(f"Window ID Before: {self.window_id_before}")
        print(f"Window ID After: {self.window_id_after}")


class Drift:
    last_assigned_id = 0

    def __init__(self, drift_type, drift_process_changes):
        # Increment the last assigned ID
        Drift.last_assigned_id += 1

        self.id = Drift.last_assigned_id
        self.drift_type = drift_type
        self.drift_process_changes = drift_process_changes
        self.drift_class = self.get_drift_class()

    def get_drift_class(self):
        if len(self.drift_process_changes) > 1:
            return 'complex'
        else:
            return 'simple'

    def print_info(self):
        print('#'*80)
        print(f"Drift ID: {self.id}")
        print(f"Drift Type: {self.drift_type}")
        print(f"Drift Process Changes:")
        for process_change in self.drift_process_changes:
            process_change.print_info()
        print(f"Drift Class: {self.drift_class}")
