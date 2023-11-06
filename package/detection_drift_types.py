from package import configurations as config
from package.classes_axillary import ChangeType, DriftType
from package.classes_concept_drift import ChangePoint, ProcessChange, Drift


def step_3_drift_detection(Precalculations, all_change_points, all_process_changes):

    drift_collection_recurring = detect_recurring_drifts(all_process_changes, Precalculations)
    drift_collection_incremental = detect_incremental_drifts(drift_collection_recurring, all_process_changes,
                                                             all_change_points, Precalculations)
    drift_collection_simple = detect_simple_drifts(all_process_changes, drift_collection_recurring,
                                                   drift_collection_incremental)
    drift_collection = drift_collection_recurring + drift_collection_incremental + drift_collection_simple
    return drift_collection


def detect_recurring_drifts(all_process_changes, Precalculations):
    # Initialize a set to store detected subsets of recurring process changes
    recurring_process_changes = []

    # Extend process_change sequence with c_0
    log_start_change_point = ChangePoint(0, 'log_start', ChangeType.sudden.value, 'na', 0, id=0)
    process_change_instance_0 = ProcessChange(change_type=ChangeType.sudden.value,
                                              change_point_start=log_start_change_point,
                                              change_point_end=log_start_change_point,
                                              window_id_before='na',
                                              window_id_after=all_process_changes[0].window_id_before,
                                              id=0)
    all_process_changes_ext = [process_change_instance_0, *all_process_changes]

    # For each process change...
    for i, process_change_i in enumerate(all_process_changes_ext):
        # ... that is not already assigned
        if process_change_i.id not in [item.id for cluster in recurring_process_changes for item in cluster]:
            # Initialize cluster
            recurring_process_changes_cluster = [process_change_i]
            # For each indirect successor
            for j, process_change_j in enumerate(all_process_changes_ext[i + 2:]):
                pv_i = process_change_i.window_id_after
                pv_j = process_change_j.window_id_after
                # Consider behavioral similarity
                #if behrepr_similarity.loc[pv_i, pv_j] >= config.RECURRING_DRIFT_PAR / 100:
                if Precalculations.behrepr_similarity.loc[pv_i, pv_j] >= config.RECURRING_DRIFT_PAR / 100 and\
                        process_change_j.id - 1 not in [pc.id for pc in recurring_process_changes_cluster]:
                    recurring_process_changes_cluster.append(process_change_j)
            # Add cluster to the main list if there is more than one process change in the cluster
            if len(recurring_process_changes_cluster) > 1:
                recurring_process_changes.append(recurring_process_changes_cluster)

    # Detect recurring change patterns and define recurring drifts
    recurring_drift_change_id_groups = find_recurring_change_patterns(recurring_process_changes)
    drift_collection = define_complex_drift_instances(recurring_drift_change_id_groups, all_process_changes_ext,
                                                      DriftType.complex_recurring.value)

    return drift_collection


def detect_incremental_drifts(drift_collection_recurring, all_process_changes, all_change_points, Precalculations):
    MIN_SEQUENCE_LENGTH = 2

    # Get already assigned to recurring drifts change point ids
    assigned_rec_change_points = sorted(
        {c.change_start.id for drift in drift_collection_recurring for c in drift.drift_process_changes} |
        {c.change_end.id for drift in drift_collection_recurring for c in drift.drift_process_changes}
    )

    # Initialize main and interim sequences for incremental changes
    incr_sequences = []
    current_sequence = []
    # For all change points
    for change_point in all_change_points:
        # Check if it is assigned and if the similarity is above the threshold
        is_rec_change_point = change_point.id in assigned_rec_change_points
        sim_value = Precalculations.behrepr_similarity.loc[change_point.window_id_before, change_point.window_id_after]
        if not is_rec_change_point and sim_value > config.INCREMENTAL_DRIFT_PAR / 100:
            # If so, add change point to the list if the list is
            if not current_sequence or current_sequence[-1].id == change_point.id - 1:
                current_sequence.append(change_point)
            else:
                if len(current_sequence) >= MIN_SEQUENCE_LENGTH:
                    incr_sequences.append(current_sequence)
                current_sequence = [change_point]

    if len(current_sequence) >= MIN_SEQUENCE_LENGTH:
        incr_sequences.append(current_sequence)

    # Find relevant process changes from change points
    incremental_process_changes = find_process_changes_from_change_points(incr_sequences, all_process_changes)
    incremental_process_changes = [seq for seq in incremental_process_changes if len(seq) > 1]

    # Define incremental drifts
    drift_collection = define_complex_drift_instances(incremental_process_changes,
                                                      all_process_changes,
                                                      DriftType.complex_incremental.value)

    return drift_collection


def detect_simple_drifts(all_process_changes, drift_collection_recurring, drift_collection_incremental):
    drift_collection = drift_collection_recurring + drift_collection_incremental
    drift_collection_assigned_process_change_ids = [change.id for drift in drift_collection for change in
                                                    drift.drift_process_changes]
    all_non_assigned_process_changes = [pc for pc in all_process_changes if
                                        pc.id not in drift_collection_assigned_process_change_ids]
    drift_collection_simple = define_simple_drift_instances(all_non_assigned_process_changes)

    return drift_collection_simple


def find_recurring_change_patterns(recurring_process_changes):
    rec_change_id_clusters = [[instance.id for instance in cluster] for cluster in recurring_process_changes]

    recurring_drift_change_ids = []
    current_sequence = []

    for id_cluster in rec_change_id_clusters:
        if not current_sequence or id_cluster[0] <= current_sequence[-1]:
            # If there is an overlap, extend the current sequence
            current_sequence.extend(id_cluster)
        else:
            # If there is no overlap, start a new sequence
            recurring_drift_change_ids.append(current_sequence)
            current_sequence = id_cluster

    # Append the last sequence
    if current_sequence:
        recurring_drift_change_ids.append(current_sequence)

    recurring_drift_change_ids_sorted = [sorted(sublist) for sublist in recurring_drift_change_ids]
    return recurring_drift_change_ids_sorted


def define_simple_drift_instances(all_non_assigned_process_changes):
    drift_collection = []
    if len(all_non_assigned_process_changes) > 0:
        for process_change in all_non_assigned_process_changes:
            if process_change.change_type == ChangeType.sudden.value:
                drift_instance = Drift(DriftType.simple_sudden.value, [process_change])
            else:
                drift_instance = Drift(DriftType.simple_gradual.value, [process_change])
            drift_collection.append(drift_instance)

    return drift_collection


def define_complex_drift_instances(drift_change_id_groups, all_changes, drift_type):
    drift_collection = []
    if len(drift_change_id_groups) > 0:
        for drift_change_id_group in drift_change_id_groups:
            drift_process_changes = []
            for change_id in drift_change_id_group:
                process_change_instance = [instance for instance in all_changes if instance.id == change_id]
                drift_process_changes.append(process_change_instance[0])
            recurring_drift_instance = Drift(drift_type, drift_process_changes)
            drift_collection.append(recurring_drift_instance)

    return drift_collection


def find_process_changes_from_change_points(seq_of_change_points, all_process_changes):
    seq_incr_process_change_ids = []
    for subseq in seq_of_change_points:
        process_change_ids_rel_sub = []
        for cp in subseq:
            for change_point in all_process_changes:
                change_point_cp_ids = set([change_point.change_start.id, change_point.change_end.id])
                if cp.id in change_point_cp_ids:
                    process_change_ids_rel_sub.append(change_point.id)
        seq_incr_process_change_ids.append(sorted(list(set(process_change_ids_rel_sub))))

    return seq_incr_process_change_ids


