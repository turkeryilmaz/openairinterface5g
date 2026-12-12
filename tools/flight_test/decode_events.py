#!/usr/bin/env python3
"""Decode only numeric OAI flight events, retaining malformed/unclean indicators."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

NAMES = dict(zip([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31,
                  40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
                  65, 66, 67, 68, 69],
                 ['UE_SYNC', 'UE_AGC', 'UE_MEASUREMENTS', 'UE_RA', 'UE_RRC', 'UE_PDU', 'UE_TA',
                  'UE_NAS', 'UE_RRC_TIMER', 'UE_CONTROL', 'GNB_SLOT', 'GNB_UE_BYTES', 'GNB_UE_RADIO', 'GNB_RA', 'GNB_UE_LINK',
                  'GNB_DL_HARQ', 'GNB_UL_HARQ', 'UE_NAS_COUNT', 'RADIO_RX', 'RADIO_TX',
                  'RADIO_GAIN', 'RADIO_GAIN_TIME', 'RADIO_RX_LEVEL', 'UE_TX_POWER_REQUEST', 'GNB_TX_REFERENCE',
                  'RADIO_RX_DECISION', 'RADIO_RX_DECISION_INPUT', 'RADIO_TX_LEVEL', 'RADIO_TX_LEVEL_STATE',
                  'RADIO_TX_POWER', 'RADIO_TX_POWER_SAMPLES', 'RADIO_TX_REJECT', 'RADIO_TX_POWER_QUALITY', 'UE_TX_CONTROL', 'UE_PATHLOSS_STATE',
                  'UE_SSB_MEASUREMENT', 'UE_SSB_MEASUREMENT_CONTEXT', 'RADIO_RX_PEAK_ENVELOPE', 'RADIO_TX_RELATIVE_POWER',
                  'RADIO_TX_RELATIVE_QUALITY', 'RADIO_TX_RELATIVE_CONFIG', 'RADIO_TX_RELATIVE_ERASURE',
                  'UE_TX_RELATIVE_BOUNDS', 'RADIO_TX_RELATIVE_SAMPLES', 'RADIO_TX_RELATIVE_GATE',
                  'GNB_PRACH_DECISION', 'GNB_PRACH_TIMING', 'GNB_PRACH_CONFIG', 'UE_TX_RELATIVE_ANCHOR', 'UE_SYNC_ALIGNMENT']))
FIELDS = ['source_file', 'source_line', 'name', 'event', 'ring', 'sequence', 'mono_ns', 'realtime_ns',
          'a', 'b', 'c', 'd', 'e', 'f']

INT64_MIN = -(1 << 63)
UINT64_MASK = (1 << 64) - 1
# Each timing record remains independent. In particular, an asynchronous UHD
# event is not assigned to the most recently submitted packet or repeated SFN.
TIMING_LAYOUTS = {
    70: ('RADIO_TX_SUBMIT', ('radio_type', 'raw_requested_ticks', 'final_ticks', 'requested_samples', 'flags', 'advance_samples')),
    71: ('RADIO_TX_QUEUE', ('radio_type', 'final_ticks', 'requested_samples', 'queue_depth', 'queue_action', 'discarded_count')),
    72: ('RADIO_TX_SEND', ('radio_type', 'send_sequence', 'final_ticks', 'requested_samples', 'metadata_flags', 'channels')),
    73: ('RADIO_TX_RESULT', ('radio_type', 'send_sequence', 'final_ticks', 'requested_samples', 'accepted_samples', 'send_outcome')),
    74: ('RADIO_TX_ASYNC', ('radio_type', 'backend_event_code', 'channel', 'device_ticks', 'metadata_flags', 'reserved')),
    75: ('RADIO_TX_REORDER', ('radio_type', 'reorder_ticks', 'requested_samples', 'flags', 'reorder_stage', 'reorder_detail')),
    76: ('UE_TX_ORIGIN', ('radio_index', 'ue', 'ue_relative_ticks', 'origin_ticks', 'raw_requested_ticks', 'requested_samples')),
    77: ('RADIO_RX_DISCONTINUITY', ('radio_type', 'device_ticks', 'expected_ticks', 'received_samples', 'backend_event_code', 'rx_flags')),
    80: ('GNB_PRACH_WINDOW', ('prach_token', 'frame_slot', 'occasion_key', 'window_first_ticks', 'window_end_ticks', 'provenance_flags')),
    81: ('GNB_PRACH_LAYOUT', ('prach_token', 'buffer_offset', 'cp_reps', 'dft_ta', 'bins_antennas', 'sample_rate_hz')),
    82: ('GNB_PRACH_GAIN', ('prach_token', 'gain_flags', 'gain_generation', 'rx_gain_millidb', 'window_first_ticks', 'window_end_ticks')),
    83: ('GNB_PRACH_LEVEL', ('prach_token', 'window_first_ticks', 'window_end_ticks', 'power_fs_nano', 'peak_fs_nano', 'component_counts')),
    84: ('GNB_PRACH_DECISION_LINK', ('prach_token', 'frame_slot', 'occasion_key', 'decision_flags', 'energy_tenth_db', 'noise_threshold')),
    85: ('UE_TX_SCHEDULE', ('ue', 'sync_epoch', 'absolute_tx_slot', 'ue_relative_ticks', 'deadline_ns', 'requested_samples')),
    86: ('UE_TX_DEADLINE', ('ue', 'sync_epoch', 'ue_relative_ticks', 'check_ns', 'lateness_ns', 'error_flags')),
    87: ('UE_SYNC_EPOCH', ('ue', 'sync_epoch', 'ue_relative_ticks', 'decoded_sfn', 'cfo_hz', 'frame_samples')),
    88: ('UE_PRACH_SPAN', ('ue', 'frame_slot', 'buffer_offset', 'waveform_samples', 'cp_samples', 'dft_samples')),
    89: ('UE_TX_ANCHOR', ('ue', 'sync_epoch', 'ue_relative_ticks', 'rx_end_ticks', 'rx_end_host_ns', 'guard_rate')),
    90: ('UE_TX_CHANNEL_CONTEXT', ('ue', 'sync_epoch', 'frame_slot', 'ue_relative_ticks', 'channel_code', 'preamble_index')),
    91: ('UE_PRACH_LUT', ('ue', 'frame_slot', 'lut_hit', 'waveform_samples', 'dft_samples', 'amplitude')),
    100: ('GNB_PRACH_CORRELATION_RAW', ('prach_token', 'preamble_root', 'delay_bin', 'correlation_peak', 'correlation_total', 'correlation_shape')),
    101: ('GNB_PRACH_CRITERION', ('prach_token', 'reference_mode', 'threshold_tenth_db', 'legacy_reference_tenth_db', 'candidate_energy_tenth_db', 'criterion_flags')),
    102: ('GNB_PRACH_REPETITION', ('prach_token', 'repetition', 'repetition_peak_bin', 'repetition_peak', 'repetition_total', 'candidate_complex')),
    103: ('GNB_PRACH_COMBINING', ('prach_token', 'combining_flags', 'repetitions', 'coherent_wraps', 'prach_format', 'antennas')),
    104: ('GNB_PRACH_REPETITION_SPECTRUM', ('prach_token', 'repetition', 'spectral_total', 'spectral_peak', 'sequence_bins', 'spectrum_valid')),
    105: ('GNB_PRACH_COMBINED_SPECTRUM', ('prach_token', 'combined_spectral_total', 'separate_spectral_total', 'repetitions', 'coherent_wraps', 'sequence_bins')),
    106: ('UE_UL_RETIRE', ('ue', 'frame', 'slot', 'reason', 'reason_value_a', 'reason_value_b')),
    107: ('UE_PRACH_POWER_INPUT', ('raw_request', 'preamble_target', 'pathloss', 'ramp_count', 'ramp_step', 'config_generation')),
    108: ('UE_PRACH_RELATIVE_RAMP', ('first_selected', 'first_raw_request', 'request_delta', 'unbounded_coordinate', 'selected_coordinate', 'saturation')),
    109: ('UE_RADIO_STOP', ('radio_index', 'direction', 'requested_samples', 'returned_samples', 'device_ticks', 'origin_initialized')),
    110: ('GNB_PUSCH_DETECTION', ('frame_slot', 'rnti', 'signal_power_linear', 'noise_power_linear', 'threshold_tenth_db', 'detected_raw')),
    111: ('GNB_PUSCH_RESULT', ('frame_slot', 'rnti', 'pusch_layout', 'ul_cqi_raw', 'timing_advance_raw', 'pusch_outcome')),
    112: ('UE_TA_APPLIED', ('ue', 'frame_slot', 'command_flags', 'before_samples', 'after_samples', 'samples_per_subframe')),
    113: ('RADIO_RX_PHASE', ('stage', 'phase', 'previous_phase', 'phase_start_ns', 'previous_pending', 'result_outstanding')),
    114: ('UE_TX_BARRIER_STOP', ('ue', 'frame', 'slot', 'barrier_capacity', 'radio_index', 'reserved')),
    115: ('UE_TX_RELATIVE_TRANSLATION', ('channel', 'raw_request', 'reference_correction_db', 'translated_request',
                                      'minimum_coordinate', 'maximum_coordinate')),
    116: ('UE_PDSCH_RESULT', ('identity', 'sync_epoch', 'absolute_rx_slot', 'result', 'coding', 'geometry')),
    117: ('UE_PDSCH_RX_CONTEXT', ('identity', 'sync_epoch', 'absolute_rx_slot', 'gain_generation', 'rx_gain_millidb', 'context')),
    118: ('GNB_PDSCH_GRANT', ('identity', 'frame_slot', 'harq_state', 'coding', 'geometry', 'feedback_frame_slot')),
    119: ('RLC_FAILURE', ('ue_id', 'is_gnb', 'is_srb', 'rb_id', 'handler_present', 'reason')),
    120: ('UE_PDSCH_INPUT', ('identity', 'sync_epoch', 'absolute_rx_slot', 'sequences', 'mapping', 'limits')),
    121: ('GNB_PDSCH_INPUT', ('identity', 'frame_slot', 'harq_state', 'sequences', 'mapping', 'limits')),
    122: ('UE_PDSCH_LLR', ('identity', 'sync_epoch', 'absolute_rx_slot', 'counts', 'sum_abs', 'extrema')),
    123: ('RADIO_TX_BURST_BOUNDARY', ('radio_type', 'send_sequence', 'previous_end_ticks', 'final_ticks', 'requested_samples', 'boundary_flags')),
    124: ('RADIO_TX_START_RESULT', ('radio_type', 'send_sequence', 'final_ticks', 'requested_samples', 'accepted_samples', 'send_outcome')),
    125: ('GNB_PUCCH_HARQ', ('identity', 'frame_slot', 'harq_pid', 'outcome', 'ul_cqi_raw', 'round_before')),
    126: ('UE_TA_AGGREGATE_APPLIED', ('ue', 'frame_slot', 'signed_command', 'before_samples', 'after_samples', 'samples_per_subframe')),
    127: ('GNB_UL_MAC_REJECT', ('rnti', 'frame_slot', 'harq_pid', 'pdu_bytes', 'is_msg3_or_msga', 'reserved')),
    128: ('PDCP_RX_STATE', ('ue_id', 'bearer_identity', 'received_sn', 'rx_deliv', 'rx_next', 'discarded_pdus')),
    129: ('GNB_UE_BLER', ('identity', 'ue_context', 'dl_bler_millionths', 'ul_bler_millionths', 'dl_last_scheduled', 'ul_last_scheduled')),
    130: ('GNB_UE_CONTEXT', ('identity', 'ue_context', 'frame', 'dl_max_attempts', 'ul_max_attempts', 'reserved')),
    131: ('GNB_DL_HARQ_HIGH', ('rnti', 'round4', 'round5', 'round6', 'round7', 'max_attempts')),
    132: ('GNB_UL_HARQ_HIGH', ('rnti', 'round4', 'round5', 'round6', 'round7', 'max_attempts')),
}
NAMES.update({number: layout[0] for number, layout in TIMING_LAYOUTS.items()})


def decode_pdsch_geometry(word):
    fields = (('rb_start', 0, 9), ('rb_count', 9, 9), ('bwp_start', 18, 9), ('bwp_size', 27, 9),
              ('start_symbol', 36, 4), ('symbol_count', 40, 4), ('mcs', 44, 5), ('qm', 49, 4),
              ('layers', 53, 4), ('mcs_table', 57, 2), ('base_graph', 59, 2), ('dmrs_type', 61, 1),
              ('resource_allocation_type', 62, 1))
    return {name: None if word == INT64_MIN else (word >> shift) & ((1 << width) - 1)
            for name, shift, width in fields}


def decode_radio_timing(event):
    layout = TIMING_LAYOUTS.get(event['event'])
    if layout is None:
        return None
    row = {key: event.get(key) for key in ('source_file', 'source_line', 'event', 'ring', 'sequence', 'mono_ns', 'realtime_ns')}
    row['name'] = layout[0]
    row.update(zip(layout[1], (event[key] for key in 'abcdef')))
    # Preserve packed values alongside their interpretations and unknown bits.
    if event['event'] in (129, 130):
        identity = event['a'] & UINT64_MASK
        row.update(rnti=identity & 0xffff, cell_id=(identity >> 16) & 0xffff,
                   module_id=(identity >> 32) & 0xffff, unknown_identity_bits=identity >> 48)
        if event['event'] == 129:
            for direction, field in (('dl', 'c'), ('ul', 'd')):
                raw = event[field]
                row[direction + '_bler'] = raw / 1000000 if 0 <= raw <= 1000000 else None
    elif event['event'] == 128:
        row.update(rb_id=(event['b'] >> 16) & 0xffffffff, is_srb=bool(event['b'] & 2), is_gnb=bool(event['b'] & 1))
    elif event['event'] == 125:
        identity = event['a'] & UINT64_MASK
        for name, shift in (('rnti', 0), ('module_id', 16), ('cell_id', 32)):
            row[name] = None if event['a'] == INT64_MIN else (identity >> shift) & 0xffff
        row['unknown_identity_bits'] = None if event['a'] == INT64_MIN else identity >> 48
        outcome = event['d'] & UINT64_MASK
        for name, shift in (('harq_value', 0), ('confidence', 8), ('harq_bit', 16), ('num_harq', 24),
                            ('pucch_format', 32), ('pdu_bitmap', 40)):
            row[name] = (outcome >> shift) & 0xff
        row['is_ra'] = bool(outcome & (1 << 48))
        row['unknown_outcome_bits'] = outcome >> 49
        row['mac_success'] = row['harq_value'] == 0 and row['confidence'] == 0
    elif event['event'] == 124:
        row['send_outcome_name'] = {0: 'returned', 1: 'exception'}.get(event['f'], 'unknown')
    elif event['event'] == 123:
        flags = event['f'] & UINT64_MASK
        for name, bit in (('caller_first', 0), ('caller_last', 1), ('previous_end_valid', 2),
                          ('underflow_trigger', 3), ('timestamp_mismatch', 4), ('previous_end_unknown', 5), ('empty_end', 6),
                          ('time_error_trigger', 7)):
            row[name] = bool(flags & (1 << bit))
        row['unknown_boundary_bits'] = flags & ~0xff
        if not row['previous_end_valid']:
            row['previous_end_ticks'] = None
    elif event['event'] == 122:
        identity = event['a'] & UINT64_MASK
        row.update(ue=identity & 0xffff, rnti=(identity >> 16) & 0xffff,
                   codeword=(identity >> 32) & 0xff, rnti_type=(identity >> 40) & 0xff,
                   stage=(identity >> 48) & 0xff, unknown_identity_bits=identity >> 56)
        for name, shift in (('sample_count', 0), ('zero_count', 16), ('unit_count', 32), ('rail_count', 48)):
            row[name] = (event['d'] >> shift) & 0xffff
        for name, shift in (('minimum', 0), ('maximum', 16)):
            value = (event['f'] >> shift) & 0xffff
            row[name] = value - 65536 if value & 0x8000 else value
        row['unknown_extrema_bits'] = (event['f'] & UINT64_MASK) >> 32
        n = row['sample_count']
        row['sample_valid'] = (1 <= n <= 64 and 0 <= row['zero_count'] <= row['unit_count'] <= n
                               and 0 <= row['rail_count'] <= n and row['unit_count'] + row['rail_count'] <= n
                               and 0 <= row['sum_abs'] <= n * 32768 and row['minimum'] <= row['maximum']
                               and row['stage'] == 0 and row['unknown_extrema_bits'] == 0)
        row['mean_abs'] = row['sum_abs'] / n if row['sample_valid'] else None
    elif event['event'] in (120, 121):
        ue = event['event'] == 120
        identity = event['a'] & UINT64_MASK
        row['rnti'] = ((identity >> 16) if ue else identity) & 0xffff if event['a'] != INT64_MIN else None
        if ue:
            row.update(ue=identity & 0xffff, codeword=(identity >> 32) & 0xff,
                       rnti_type=(identity >> 40) & 0xff, stage=(identity >> 48) & 0xff)
        else:
            state = event['c'] & UINT64_MASK
            row.update(pci=(identity >> 16) & 0xffff if event['a'] != INT64_MIN else None,
                       harq_id=state & 31 if event['c'] != INT64_MIN else None,
                       round=(state >> 5) & 0xff if event['c'] != INT64_MIN else None,
                       rv=(state >> 13) & 3 if event['c'] != INT64_MIN else None,
                       ndi=(state >> 15) & 1 if event['c'] != INT64_MIN else None)
        for word, fields in (('d', (('data_scrambling_id', 0, 16), ('dmrs_scrambling_id', 16, 16),
                                   ('dmrs_ports', 32, 16), ('nscid', 48, 8), ('reference_point', 56, 8))),
                             ('e', (('dmrs_cdm_groups', 0, 8), ('vrb_to_prb_mapping_raw', 8, 8),
                                   ('pdu_bitmap', 16, 16), ('csi_rate_match_count', 32, 8))),
                             ('f', (('tbslbrm_raw', 0, 32), ('target_code_rate_raw', 32, 16)))):
            for name, shift, width in fields:
                row[name] = None if event[word] == INT64_MIN else (event[word] >> shift) & ((1 << width) - 1)
        if row['csi_rate_match_count'] == 255:
            row['csi_rate_match_count'] = None
        row['ptrs_present'] = bool(row['pdu_bitmap'] & 1) if row['pdu_bitmap'] is not None else None
        row['unknown_mapping_bits'] = (event['e'] & UINT64_MASK) >> 40 if event['e'] != INT64_MIN else None
        row['unknown_limits_bits'] = (event['f'] & UINT64_MASK) >> 48 if event['f'] != INT64_MIN else None
    elif event['event'] in (116, 117):
        identity = event['a'] & UINT64_MASK
        row.update(ue=identity & 0xffff, rnti=(identity >> 16) & 0xffff,
                   codeword=(identity >> 32) & 0xff, rnti_type=(identity >> 40) & 0xff,
                   stage=(identity >> 48) & 0xff, unknown_identity_bits=identity >> 56)
        stage = row['stage']
        row['stage_name'] = {0: 'decode', 1: 'indication', 2: 'early_return', 3: 'skipped'}.get(stage, 'unknown')
        if event['event'] == 116:
            state, coding = event['d'] & UINT64_MASK, event['e'] & UINT64_MASK
            available = event['d'] != INT64_MIN
            row.update(harq_id=state & 31 if available else None,
                       round=(state >> 5) & 0xff if available else None,
                       rv=(state >> 13) & 3 if available else None,
                       new_data=bool(state & (1 << 15)) if available else None,
                       reason=(state >> 26) & 7 if available else None,
                       unknown_result_bits=state & (3 << 30) if available else None)
            row['reason_name'] = {0: 'normal', 1: 'late_owner', 2: 'segment_count', 3: 'coded_bits',
                                  4: 'decoder_error', 5: 'inactive'}.get(row['reason'], 'unknown')
            for name, bit in (('first_rx', 16), ('soft_buffer_clear_requested', 17), ('segment_checked', 18),
                              ('segment_ok', 19), ('global_crc_checked', 20), ('global_crc_ok', 21),
                              ('zero_pdu_rejected', 22), ('decode_result', 23), ('owner_matches', 24),
                              ('indication_ack', 25), ('decoder_fields_valid', 29)):
                row[name] = bool(state & (1 << bit)) if available else None
            if stage != 1:
                row['indication_ack'] = None
            if stage not in (0, 2):
                row['soft_buffer_clear_requested'] = None
            if stage != 0:
                row['zero_pdu_rejected'] = None
            for flag, checked in (('segment_ok', 'segment_checked'), ('global_crc_ok', 'global_crc_checked')):
                if not row[checked]:
                    row[flag] = None
            decoder_error = row['reason'] == 4
            counts_valid = row['decoder_fields_valid'] and not decoder_error
            row['processed_segments'] = (state >> 32) & 0xffff if counts_valid else None
            row['code_blocks'] = (state >> 48) & 0xffff if counts_valid else None
            error = (state >> 32) & 0xffffffff
            row['decoder_error'] = (error - (1 << 32) if error & (1 << 31) else error) if decoder_error else None
            row['tbs_bits'] = coding & 0xffffff if event['e'] != INT64_MIN else None
            row['coded_bits'] = (coding >> 24) & 0xffffff if event['e'] != INT64_MIN and stage != 1 else None
            row['dmrs_symbol_mask'] = (coding >> 48) & 0x3fff if event['e'] != INT64_MIN and stage != 1 else None
            row['unknown_coding_bits'] = coding >> 62 if event['e'] != INT64_MIN else None
            row.update(decode_pdsch_geometry(event['f']))
        else:
            context = event['f'] & UINT64_MASK
            owner = context & 0xffffffff
            row['armed_frame_slot'] = owner if owner != 0xffffffff else None
            for name, bit in (('gain_present', 32), ('gain_valid', 33), ('level_valid', 34),
                              ('near_rail', 35), ('finite_gain', 36), ('measurement_valid', 37)):
                row[name] = bool(context & (1 << bit))
            row['unknown_context_bits'] = context >> 38
    elif event['event'] == 118:
        identity, state, coding = (event[key] & UINT64_MASK for key in 'acd')
        row.update(rnti=identity & 0xffff if event['a'] != INT64_MIN else None,
                   pci=(identity >> 16) & 0xffff if event['a'] != INT64_MIN else None,
                   unknown_identity_bits=identity >> 32 if event['a'] != INT64_MIN else None,
                   harq_id=state & 31 if event['c'] != INT64_MIN else None,
                   round=(state >> 5) & 0xff if event['c'] != INT64_MIN else None,
                   rv=(state >> 13) & 3 if event['c'] != INT64_MIN else None,
                   ndi=(state >> 15) & 1 if event['c'] != INT64_MIN else None,
                   unknown_harq_bits=state >> 16 if event['c'] != INT64_MIN else None,
                   tbs_bits=coding & 0xffffff if event['d'] != INT64_MIN else None,
                   target_code_rate_raw=(coding >> 24) & 0xffff if event['d'] != INT64_MIN else None,
                   dmrs_symbol_mask=(coding >> 40) & 0x3fff if event['d'] != INT64_MIN else None,
                   unknown_coding_bits=coding >> 54 if event['d'] != INT64_MIN else None)
        row.update(decode_pdsch_geometry(event['e']))
    elif event['event'] == 119:
        row['role'] = {0: 'ue', 1: 'gnb'}.get(event['b'], 'unknown')
        row['bearer_type'] = {0: 'DRB', 1: 'SRB'}.get(event['c'], 'unknown')
        row['reason_name'] = {1: 'max_retransmissions'}.get(event['f'], 'unknown')
    elif event['event'] == 115:
        row['channel_name'] = {1: 'PRACH', 2: 'PUSCH', 3: 'PUCCH', 4: 'SRS'}.get(event['a'], 'unknown')
        row['power_unit'] = 'uncalibrated_relative_coordinate'
    elif event['event'] == 112:
        flags = event['c'] & UINT64_MASK
        row['ta_command'] = flags & 0xffff
        row['command_type'] = 'rar' if flags & (1 << 16) else 'relative_mac_ce'
        row['unknown_command_bits'] = flags & ~0x1ffff
        row['delta_samples'] = event['e'] - event['d']
        rate = event['f']
        row['after_microseconds'] = event['e'] * 1000 / rate if rate > 0 else None
        row['delta_microseconds'] = row['delta_samples'] * 1000 / rate if rate > 0 else None
    elif event['event'] == 113:
        row['stage_name'] = {0: 'requested', 1: 'completed'}.get(event['a'], 'unknown')
        row['phase_name'] = {0: 'acquisition', 1: 'tracking'}.get(event['b'], 'unknown')
        row['previous_phase_name'] = {0: 'acquisition', 1: 'tracking'}.get(event['c'])
    elif event['event'] == 110:
        row['detected'] = event['f'] == 1 if event['f'] in (0, 1) else None
        signal, noise = event['c'], event['d']
        row['signal_noise_ratio_db'] = 10 * math.log10(signal / noise) if signal > 0 and noise > 0 else None
    elif event['event'] == 111:
        layout, outcome = event['c'] & UINT64_MASK, event['f'] & UINT64_MASK
        row['harq_id'] = layout & 0xff
        row['rb_start'] = (layout >> 8) & 0xffff
        row['rb_count'] = (layout >> 24) & 0xffff
        row['layers'] = (layout >> 40) & 0xff
        row['bwp_start'] = (layout >> 48) & 0x1ff
        row['unknown_layout_bits'] = layout & ~((1 << 57) - 1)
        row['crc_failed'], row['dtx'] = bool(outcome & 1), bool(outcome & 2)
        row['rssi_raw'] = (outcome >> 16) & 0xffff
        row['rssi_available'] = not row['dtx']
        row['unknown_outcome_bits'] = outcome & ~((0xffff << 16) | 3)
    elif event['event'] == 106:
        if event['d'] == 1:
            row['previous_generation'], row['current_generation'] = event['e'], event['f']
        elif event['d'] == 2:
            row['retired_pdu_type'], row['uci_mask'] = event['e'], event['f']
    elif event['event'] == 86:
        row['deadline_error'] = (event['f'] & UINT64_MASK) >> 32
        row['flags'] = event['f'] & 0xffffffff
        row['check_valid'] = event['d'] != INT64_MIN and row['deadline_error'] == 0
    elif event['event'] == 89:
        row['guard_samples'] = (event['f'] & UINT64_MASK) >> 32
        row['samples_per_subframe'] = event['f'] & 0xffffffff
    elif event['event'] == 100:
        row['linear_preamble'] = event['b'] & 0xffff
        row['linear_root_offset'] = (event['b'] & UINT64_MASK) >> 16
        row['linear_raw_delay'] = event['c'] & 0xffffffff
        row['linear_absolute_bin'] = (event['c'] & UINT64_MASK) >> 32
        row['correlation_bins'] = event['f'] & 0xffffffff
        row['antennas'] = (event['f'] & UINT64_MASK) >> 32
        peak, total = event['d'], event['e']
        row['peak_mean_db'] = 10 * math.log10(peak * row['correlation_bins'] / total) if peak > 0 and total > 0 else None
    elif event['event'] == 101:
        row['noise_ready'] = bool(event['f'] & 1)
        row['legacy_threshold_pass'] = bool(event['f'] & 2)
        row['normalized_threshold_pass'] = bool(event['f'] & 4)
        row['selected_threshold_pass'] = bool(event['f'] & 8)
        row['accepted'] = bool(event['f'] & 16)
        row['correlation_precision_valid'] = bool(event['f'] & 32)
    elif event['event'] == 102:
        real, imag = event['f'] & 0xffff, (event['f'] >> 16) & 0xffff
        row['candidate_real'] = real - 0x10000 if real & 0x8000 else real
        row['candidate_imag'] = imag - 0x10000 if imag & 0x8000 else imag
    elif event['event'] == 103:
        row['snapshot_allocated'] = bool(event['b'] & 1)
        row['capture_valid'] = bool(event['b'] & 2)
        row['repetitions_complete'] = bool(event['b'] & 4)
        row['repetition_mask'] = (event['b'] & UINT64_MASK) >> 16
    # INT64_MIN is unavailable only where explicitly defined by the producer.
    nullable = {
        72: ('final_ticks',), 73: ('accepted_samples', 'final_ticks'), 74: ('device_ticks',), 77: ('device_ticks', 'expected_ticks'),
        80: ('window_first_ticks', 'window_end_ticks'),
        81: ('buffer_offset', 'cp_reps', 'dft_ta', 'bins_antennas'),
        82: ('gain_generation', 'rx_gain_millidb',
                                                          'window_first_ticks', 'window_end_ticks'),
        83: ('window_first_ticks', 'window_end_ticks', 'power_fs_nano', 'peak_fs_nano', 'component_counts'),
        85: ('deadline_ns',), 86: ('check_ns',), 89: ('rx_end_ticks', 'rx_end_host_ns'),
        103: ('repetitions', 'coherent_wraps'),
        107: ('config_generation',),
        109: ('device_ticks',),
        116: ('sync_epoch', 'absolute_rx_slot', 'result', 'coding', 'geometry'),
        117: ('sync_epoch', 'absolute_rx_slot', 'gain_generation', 'rx_gain_millidb'),
        118: ('identity', 'harq_state', 'coding', 'geometry', 'feedback_frame_slot'),
        120: ('sync_epoch', 'absolute_rx_slot', 'sequences', 'mapping', 'limits'),
        121: ('identity', 'harq_state', 'sequences', 'mapping', 'limits'),
        122: ('sync_epoch', 'absolute_rx_slot'),
        124: ('accepted_samples', 'final_ticks'),
    }
    for key in nullable.get(event['event'], ()):
        if row[key] == INT64_MIN:
            row[key] = None
    if (80 <= event['event'] <= 84 or 100 <= event['event'] <= 105) and row['prach_token'] == INT64_MIN:
        row['prach_token'] = None
    # INT64_MIN is a representable, valid lateness; use the separate error flag.
    if event['event'] == 86 and not row['check_valid']:
        row['lateness_ns'] = None
    return row


RADIO_GAIN = 40
RADIO_GAIN_TIME = 41
RADIO_RX_LEVEL = 42
UE_TX_POWER_REQUEST = 43
GNB_TX_REFERENCE = 44
RADIO_RX_DECISION = 45
RADIO_RX_DECISION_INPUT = 46
RADIO_TX_POWER = 49
RADIO_TX_POWER_SAMPLES = 50
RADIO_TX_REJECT = 51
RADIO_TX_POWER_QUALITY = 52
UE_TX_CHANNEL_NAMES = {
    1: 'PRACH',
    2: 'PUSCH',
    3: 'PUCCH',
    4: 'SRS',
}
RADIO_TX_REJECT_CHANNEL_NAMES = {0: 'GENERIC', **UE_TX_CHANNEL_NAMES}
RADIO_GAIN_SET_RX = 0
RADIO_GAIN_SET_TX = 1
RADIO_GAIN_RETUNE = 2
RADIO_GAIN_STATUS_NAMES = {
    0: 'OK',
    1: 'BUSY',
    2: 'UNSUPPORTED',
    3: 'INVALID',
    4: 'STALE',
    5: 'CLOSED',
    6: 'BACKEND_ERROR',
    7: 'TX_PENDING',
}
RADIO_GAIN_OPERATION_NAMES = {
    RADIO_GAIN_SET_RX: 'SET_RX',
    RADIO_GAIN_SET_TX: 'SET_TX',
    RADIO_GAIN_RETUNE: 'RETUNE',
}
RADIO_GAIN_FIELDS = [
    'source_file', 'source_line', 'radio', 'generation', 'recorder_mono_ns', 'recorder_realtime_ns',
    'status_code', 'status', 'operation_code', 'operation',
    'result_valid_flags', 'result_unknown_valid_flags', 'rx_gain_valid', 'tx_gain_valid', 'device_time_valid',
    'time_metadata_joined', 'time_valid_flags', 'time_unknown_valid_flags', 'request_id',
    'requested_gain_db', 'rx_readback_db', 'tx_readback_db', 'begin_device_ticks', 'end_device_ticks',
]
RADIO_RX_LEVEL_FIELDS = [
    'source_file', 'source_line', 'radio', 'generation', 'context_valid', 'recorder_mono_ns', 'recorder_realtime_ns',
    'sample_start_ticks', 'mean_power_dbfs', 'peak_component_dbfs', 'near_rail_components', 'sampled_components',
]
RADIO_RX_DECISION_FIELDS = [
    'source_file', 'source_line', 'thread_ring', 'decision_sequence', 'source_code', 'source',
    'generation', 'context_end_sample_ticks', 'recorder_mono_ns', 'recorder_realtime_ns',
    'mean_level_dbfs', 'candidate_gain_db', 'reason_code', 'reason', 'flags_raw',
    'unknown_flag_bits', 'would_change', 'submitted', 'activity_valid', 'search_failed', 'phase',
    'input_join_status', 'input_source_file', 'input_source_line', 'input_sequence',
    'input_recorder_mono_ns', 'input_recorder_realtime_ns', 'reported_rx_gain_db',
    'peak_component_dbfs', 'error_raw_millidb', 'error_db',
]
UE_TX_POWER_FIELDS = [
    'source_file', 'source_line', 'ue', 'frame', 'slot', 'channel_code', 'channel',
    'requested_power_dbm', 'generator_reference', 'resource_raw',
    'resource_first', 'resource_count', 'start_symbol', 'symbol_count', 'detail_0', 'detail_1',
    'recorder_mono_ns', 'recorder_realtime_ns',
]
GNB_TX_REFERENCE_FIELDS = [
    'source_file', 'source_line', 'frame', 'slot', 'configured_ss_pbch_power_dbm', 'tx_amp',
    'ssb_index', 'ssb_start_symbol', 'antenna_port', 'beam_index', 'ssb_start_subcarrier',
    'recorder_mono_ns', 'recorder_realtime_ns',
]
RADIO_TX_POWER_FIELDS = [
    'source_file', 'source_line', 'thread_ring', 'power_sequence', 'frame_slot_raw', 'frame', 'slot', 'channel_code', 'channel',
    'recorder_mono_ns', 'recorder_realtime_ns', 'status_flags_raw', 'status_code', 'status',
    'status_unknown_flag_bits', 'applied', 'requested_power_dbm', 'estimated_output_power_dbm',
    'amplitude_coefficient_q30', 'sample_join_status', 'sample_source_file', 'sample_source_line',
    'sample_sequence', 'sample_recorder_mono_ns', 'sample_recorder_realtime_ns', 'sample_count', 'input_energy',
    'output_energy', 'input_peak_component', 'output_peak_component', 'quality_join_status',
    'quality_source_file', 'quality_source_line', 'quality_sequence', 'quality_recorder_mono_ns',
    'quality_recorder_realtime_ns', 'quantization_power_error_raw_millidb', 'quantization_power_error_db',
    'quantization_evm_raw_ppb', 'quantization_evm_ppb', 'profile_uncertainty_raw_millidb',
    'profile_uncertainty_db', 'component_full_scale',
    'evidence_group_sequence_span', 'evidence_interleaved_events', 'evidence_join_basis',
]
RADIO_TX_REJECT_FIELDS = [
    'source_file', 'source_line', 'thread_ring', 'sequence', 'radio', 'frame_slot_raw', 'frame', 'slot', 'channel_code', 'channel',
    'reason_code', 'reason', 'actuation_requested_raw', 'actuation_requested', 'recorder_mono_ns',
    'recorder_realtime_ns',
]

RADIO_RX_SOURCE_NAMES = {
    1: 'UE_SSB',
    2: 'GNB_PUSCH',
    3: 'UE_SEARCH',
    4: 'HEADROOM',
    5: 'GNB_ACQUISITION',
}
RADIO_RX_REASON_NAMES = {
    0: 'HOLD_INVALID',
    1: 'HOLD_UNSUPPORTED',
    2: 'HOLD_STALE',
    3: 'HOLD_TRANSITION',
    4: 'HOLD_INACTIVE',
    5: 'HOLD_DEADBAND',
    6: 'HOLD_COOLDOWN',
    7: 'HOLD_LIMIT',
    8: 'REDUCE_OVERLOAD',
    9: 'TRACK_LEVEL',
    10: 'SEARCH_STEP',
    11: 'ACQUIRE_RESOLUTION',
}
RADIO_RX_KNOWN_FLAG_MASK = (1 << 14) - 1
RADIO_RX_ERROR_REASONS = {5, 9, 11}
RADIO_TX_POWER_STATUS_NAMES = {
    0: 'OK',
    1: 'INVALID',
    2: 'UNQUALIFIED',
    3: 'MAPPING_REJECTED',
    4: 'HEADROOM',
    5: 'QUANTIZATION',
}
RADIO_TX_POWER_KNOWN_STATUS_MASK = (1 << 9) - 1
RADIO_TX_REJECT_REASON_NAMES = {
    1: 'LAYOUT',
    2: 'SPAN',
    3: 'OVERLAP',
    4: 'POWER_LIMIT',
    5: 'PROFILE',
    6: 'POWER_CONTROL',
}


def _enum_name(names, value):
    return names.get(value, f'UNKNOWN_{value}')


def _optional_milli_db(value):
    return None if value == INT64_MIN else value / 1000.0


def _optional_int64(value):
    return None if value == INT64_MIN else value


def _optional_bool(value):
    if value == 0:
        return False
    if value == 1:
        return True
    return None


def _validity_flags(value):
    flags = value & UINT64_MASK
    return {
        'valid_flags': flags,
        'unknown_valid_flags': flags & ~0x7,
        'rx_gain_valid': bool(flags & 0x1),
        'tx_gain_valid': bool(flags & 0x2),
        'device_time_valid': bool(flags & 0x4),
    }


def decode_radio_gain_event(event):
    """Return typed ID 40--42 payload data, or None for another numeric event.

    Results are intentionally partial until decode() can join a unique ID 41
    metadata record by (radio, generation). In particular, a requested gain is
    unavailable until the request ID and non-retune operation are both known.
    """
    event_id = event['event']
    if event_id == RADIO_GAIN:
        packed = event['f'] & UINT64_MASK
        flags = _validity_flags(packed >> 16)
        return {
            'record_type': 'result',
            'radio': event['a'],
            'generation': event['b'],
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
            'status_code': packed & 0xff,
            'status': _enum_name(RADIO_GAIN_STATUS_NAMES, packed & 0xff),
            'operation_code': (packed >> 8) & 0xff,
            'operation': _enum_name(RADIO_GAIN_OPERATION_NAMES, (packed >> 8) & 0xff),
            'result_valid_flags': flags['valid_flags'],
            'result_unknown_valid_flags': flags['unknown_valid_flags'],
            'rx_gain_valid': flags['rx_gain_valid'],
            'tx_gain_valid': flags['tx_gain_valid'],
            'device_time_valid': flags['device_time_valid'],
            'time_metadata_joined': False,
            'time_valid_flags': None,
            'time_unknown_valid_flags': None,
            'request_id': None,
            'requested_gain_db': None,
            'rx_readback_db': _optional_milli_db(event['d']) if flags['rx_gain_valid'] else None,
            'tx_readback_db': _optional_milli_db(event['e']) if flags['tx_gain_valid'] else None,
            'begin_device_ticks': None,
            'end_device_ticks': None,
            '_requested_gain_mdb': event['c'],
        }
    if event_id == RADIO_GAIN_TIME:
        flags = _validity_flags(event['f'])
        return {
            'record_type': 'time',
            'radio': event['a'],
            'generation': event['b'],
            'request_id': event['c'],
            'begin_device_ticks': _optional_int64(event['d']) if flags['device_time_valid'] else None,
            'end_device_ticks': _optional_int64(event['e']) if flags['device_time_valid'] else None,
            **flags,
        }
    if event_id == RADIO_RX_LEVEL:
        packed = event['f'] & UINT64_MASK
        signed_generation = event['b']
        return {
            'record_type': 'rx_level',
            'radio': event['a'],
            'generation': signed_generation if signed_generation >= 0 else -signed_generation,
            'context_valid': signed_generation > 0,
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
            'sample_start_ticks': event['c'],
            'mean_power_dbfs': _optional_milli_db(event['d']),
            'peak_component_dbfs': _optional_milli_db(event['e']),
            'near_rail_components': packed >> 32,
            'sampled_components': packed & 0xffffffff,
        }
    return None


def decode_radio_rx_decision_event(event):
    """Return typed ID 45--46 data, leaving input values unjoined."""
    event_id = event['event']
    if event_id == RADIO_RX_DECISION:
        flags = event['f'] & UINT64_MASK
        reason_code = flags & 0xff
        return {
            'record_type': 'decision',
            'thread_ring': event['ring'],
            'decision_sequence': event['sequence'],
            'source_code': event['a'],
            'source': _enum_name(RADIO_RX_SOURCE_NAMES, event['a']),
            'generation': event['b'],
            'context_end_sample_ticks': event['c'],
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
            'mean_level_dbfs': _optional_milli_db(event['d']),
            'candidate_gain_db': _optional_milli_db(event['e']),
            'reason_code': reason_code,
            'reason': _enum_name(RADIO_RX_REASON_NAMES, reason_code),
            'flags_raw': flags,
            'unknown_flag_bits': flags & ~RADIO_RX_KNOWN_FLAG_MASK,
            'would_change': bool(flags & (1 << 8)),
            'submitted': bool(flags & (1 << 9)),
            'activity_valid': bool(flags & (1 << 10)),
            'search_failed': bool(flags & (1 << 11)),
            'phase': ('TRACKING' if flags & (1 << 13) else 'ACQUISITION') if flags & (1 << 12) else None,
            'input_join_status': 'missing',
        }
    if event_id == RADIO_RX_DECISION_INPUT:
        return {
            'record_type': 'input',
            'thread_ring': event['ring'],
            'input_sequence': event['sequence'],
            'source_code': event['a'],
            'generation': event['b'],
            'context_end_sample_ticks': event['c'],
            'input_recorder_mono_ns': event['mono_ns'],
            'input_recorder_realtime_ns': event['realtime_ns'],
            'reported_rx_gain_db': _optional_milli_db(event['d']),
            'peak_component_dbfs': _optional_milli_db(event['e']),
            'error_raw_millidb': event['f'],
        }
    return None


def decode_radio_rx_peak_envelope(event):
    """Decode standalone ID57 without assuming a neighboring decision survived."""
    if event['event'] != 57:
        return None
    return dict(source_file=event['source_file'], source_line=event['source_line'],
                thread_ring=event['ring'], sequence=event['sequence'],
                recorder_mono_ns=event['mono_ns'], recorder_realtime_ns=event['realtime_ns'],
                source_code=event['a'], source=_enum_name(RADIO_RX_SOURCE_NAMES, event['a']),
                generation=event['b'], context_end_sample_ticks=event['c'],
                retained_peak_at_current_gain_dbfs=_optional_milli_db(event['d']),
                reported_rx_gain_db=_optional_milli_db(event['e']),
                peak_release_db_per_second=_optional_milli_db(event['f']))


RELATIVE_TX_FIELDS = [
    'source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns',
    'record_type', 'channel', 'frame_slot_raw', 'status', 'status_flags_raw', 'applied',
    'selected_nominal', 'requested_digital_dbfs', 'realized_digital_dbfs', 'sample_count',
    'quantization_error_db', 'quantization_evm_ppb', 'coefficient_q30', 'role', 'component_full_scale',
    'reference_dbfs', 'minimum_nominal', 'maximum_nominal', 'fixed_analog_gain_db',
    'network_pmax_nominal', 'network_pmax_alt_nominal', 'requested_nominal', 'input_energy', 'output_energy', 'input_peak_component', 'output_peak_component',
    'anchor_cell_id', 'anchor_first_nominal', 'anchor_offset_db', 'anchor_reference_nominal',
]


def decode_relative_tx(event):
    """Every record stands alone; missing neighbors do not invent a mapping or RF power."""
    kind = event['event']
    if kind not in (58, 59, 60, 61, 62, 63, 64, 68):
        return None
    row = dict(source_file=event['source_file'], source_line=event['source_line'],
               thread_ring=event['ring'], sequence=event['sequence'],
               recorder_mono_ns=event['mono_ns'], recorder_realtime_ns=event['realtime_ns'])
    if kind == 68:
        row.update(record_type='anchor', anchor_cell_id=_optional_int64(event['a']),
                   anchor_first_nominal=_optional_int64(event['b']), anchor_offset_db=_optional_int64(event['c']),
                   minimum_nominal=_optional_int64(event['d']), maximum_nominal=_optional_int64(event['e']),
                   anchor_reference_nominal=_optional_int64(event['f']))
        return row
    if kind == 60:
        row.update(record_type='configuration', role=_enum_name({0: 'UE', 1: 'GNB'}, event['a']),
                   component_full_scale=event['b'], reference_dbfs=_optional_milli_db(event['c']),
                   minimum_nominal=event['d'], maximum_nominal=event['e'],
                   fixed_analog_gain_db=_optional_milli_db(event['f']))
        return row
    row.update(channel=_enum_name(RADIO_TX_REJECT_CHANNEL_NAMES, event['a']), frame_slot_raw=event['b'])
    if kind == 64:
        row.update(record_type='admission_blocked',
                   network_pmax_nominal=None if event['c'] == INT64_MIN else event['c'],
                   network_pmax_alt_nominal=None if event['d'] == INT64_MIN else event['d'],
                   minimum_nominal=None if event['e'] == INT64_MIN else event['e'],
                   maximum_nominal=None if event['f'] == INT64_MIN else event['f'])
    elif kind == 58:
        status = event['c'] & 0xff
        row.update(record_type='mapping', status=_enum_name(RADIO_TX_POWER_STATUS_NAMES, status),
                   status_flags_raw=event['c'], applied=bool(event['c'] & 0x100),
                   selected_nominal=_optional_milli_db(event['d']),
                   requested_digital_dbfs=_optional_milli_db(event['e']),
                   realized_digital_dbfs=_optional_milli_db(event['f']) if status == 0 else None)
    elif kind == 59:
        row.update(record_type='quality', sample_count=event['c'], quantization_error_db=_optional_milli_db(event['d']),
                   quantization_evm_ppb=None if event['e'] == INT64_MIN else event['e'],
                   coefficient_q30=None if event['f'] == INT64_MIN else event['f'])
    elif kind == 61:
        row.update(record_type='erasure', status=_enum_name(RADIO_TX_POWER_STATUS_NAMES, event['c']),
                   sample_count=event['d'], applied=False)
    elif kind == 62:
        row.update(record_type='bounds', minimum_nominal=event['c'], maximum_nominal=event['d'],
                   requested_nominal=event['e'], selected_nominal=event['f'])
    else:
        peak = event['f'] & UINT64_MASK
        row.update(record_type='samples', sample_count=event['c'], input_energy=event['d'],
                   output_energy=None if event['e'] == INT64_MIN else event['e'],
                   input_peak_component=peak >> 32,
                   output_peak_component=None if event['e'] == INT64_MIN else peak & 0xffffffff)
    return row


GNB_PRACH_FIELDS = [
    'source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns',
    'record_type', 'frame_slot_raw', 'frame', 'slot', 'occasion_raw', 'gnb', 'occasion', 'frequency_index', 'start_symbol',
    'decision_raw', 'rapid', 'noise_ready', 'above_threshold', 'indication_has_space', 'accepted',
    'decision_flags_consistent', 'decision', 'rejection_reasons', 'unknown_decision_bits',
    'candidate_energy_tenth_db', 'candidate_energy_db', 'noise_i0_tenth_db', 'noise_i0_db',
    'configured_threshold_tenth_db', 'configured_threshold_db', 'noise_estimate_count', 'noise_estimate_required',
    'raw_correlation_delay', 'timing_advance', 'configuration_raw', 'prach_format', 'occasion_count',
    'restricted_set', 'unknown_configuration_bits', 'sequence_length_code', 'sequence_length', 'ncs',
    'scs_raw', 'prach_scs_code', 'ul_numerology',
]


def _signed32(value):
    return value - (1 << 32) if value & (1 << 31) else value


def decode_gnb_prach(event):
    """Retain each evaluated-occasion fragment independently; never join SFNs."""
    kind = event['event']
    if kind not in (65, 66, 67):
        return None
    row = dict(source_file=event['source_file'], source_line=event['source_line'],
               thread_ring=event['ring'], sequence=event['sequence'],
               recorder_mono_ns=_optional_int64(event['mono_ns']),
               recorder_realtime_ns=_optional_int64(event['realtime_ns']),
               record_type={65: 'decision', 66: 'timing', 67: 'configuration'}[kind],
               frame_slot_raw=_optional_int64(event['a']), occasion_raw=_optional_int64(event['b']))
    if event['a'] != INT64_MIN and event['a'] >= 0:
        row.update(frame=event['a'] // 1000, slot=event['a'] % 1000)
    if event['b'] != INT64_MIN:
        occasion = event['b'] & UINT64_MASK
        row.update(gnb=occasion & 0xffff, occasion=(occasion >> 16) & 0xff,
                   frequency_index=(occasion >> 24) & 0xff, start_symbol=occasion >> 32)
    if kind in (65, 66):
        row['decision_raw'] = _optional_int64(event['f'])
        if event['f'] != INT64_MIN:
            decision = event['f'] & UINT64_MASK
            ready, above, space, accepted = [bool(decision & (1 << bit)) for bit in range(16, 20)]
            consistent = accepted == (ready and above and space)
            failures = [reason for passed, reason in ((ready, 'NOISE_NOT_READY'),
                                                       (above, 'AT_OR_BELOW_THRESHOLD'),
                                                       (space, 'INDICATION_FULL')) if not passed]
            row.update(rapid=decision & 0xffff, noise_ready=ready, above_threshold=above,
                       indication_has_space=space, accepted=accepted, decision_flags_consistent=consistent,
                       decision=('ACCEPTED' if accepted else 'REJECTED') if consistent else 'INVALID_FLAGS',
                       rejection_reasons='|'.join(failures), unknown_decision_bits=decision & 0xfff00000)
            count = _signed32(decision >> 32)
            row['noise_estimate_count' if kind == 65 else 'noise_estimate_required'] = count
        if kind == 65:
            for payload, field in (('c', 'candidate_energy'), ('d', 'noise_i0'), ('e', 'configured_threshold')):
                value = _optional_int64(event[payload])
                row[field + '_tenth_db'] = value
                row[field + '_db'] = None if value is None else value / 10.0
        else:
            row.update(raw_correlation_delay=_optional_int64(event['c']), timing_advance=_optional_int64(event['d']),
                       noise_estimate_count=_optional_int64(event['e']))
    else:
        row.update(configuration_raw=_optional_int64(event['c']), sequence_length_code=_optional_int64(event['d']),
                   sequence_length={0: 839, 1: 139}.get(event['d']), ncs=_optional_int64(event['e']),
                   scs_raw=_optional_int64(event['f']))
        if event['c'] != INT64_MIN:
            config = event['c'] & UINT64_MASK
            row.update(prach_format=config & 0xff, occasion_count=(config >> 8) & 0xff,
                       restricted_set=_signed32((config >> 16) & 0xffffffff),
                       unknown_configuration_bits=config & 0xffff000000000000)
        if event['f'] != INT64_MIN:
            scs = event['f'] & UINT64_MASK
            row.update(prach_scs_code=_signed32(scs & 0xffffffff), ul_numerology=_signed32(scs >> 32))
    return row


def _radio_rx_decision_key(record):
    return (record['thread_ring'], record['source_code'], record['generation'], record['context_end_sample_ticks'])


def _join_radio_rx_decision_inputs(decisions, inputs):
    """Join only an unambiguous decision/input sequence from one recorder ring."""
    by_key = {}
    for decision in decisions:
        by_key.setdefault(_radio_rx_decision_key(decision), []).append(('decision', decision))
    for input_record in inputs:
        by_key.setdefault(_radio_rx_decision_key(input_record), []).append(('input', input_record))

    joined = 0
    for records in by_key.values():
        decisions_for_key = [record for kind, record in records if kind == 'decision']
        inputs_for_key = [record for kind, record in records if kind == 'input']
        if not decisions_for_key or not inputs_for_key:
            continue
        ordered = sorted(records,
                         key=lambda item: item[1]['decision_sequence']
                         if item[0] == 'decision' else item[1]['input_sequence'])
        sequences = [record['decision_sequence'] if kind == 'decision' else record['input_sequence']
                     for kind, record in ordered]
        pairs_are_ordered = (len(decisions_for_key) == len(inputs_for_key)
                             and all(sequences[index] < sequences[index + 1] for index in range(len(sequences) - 1))
                             and all(ordered[index][0] == 'decision' and ordered[index + 1][0] == 'input'
                                     for index in range(0, len(ordered), 2)))
        if not pairs_are_ordered:
            for decision in decisions_for_key:
                decision['input_join_status'] = 'ambiguous'
            continue
        for index in range(0, len(ordered), 2):
            decision = ordered[index][1]
            input_record = ordered[index + 1][1]
            decision['input_join_status'] = 'joined'
            decision['input_source_file'] = input_record['source_file']
            decision['input_source_line'] = input_record['source_line']
            decision['input_sequence'] = input_record['input_sequence']
            decision['input_recorder_mono_ns'] = input_record['input_recorder_mono_ns']
            decision['input_recorder_realtime_ns'] = input_record['input_recorder_realtime_ns']
            decision['reported_rx_gain_db'] = input_record['reported_rx_gain_db']
            decision['peak_component_dbfs'] = input_record['peak_component_dbfs']
            decision['error_raw_millidb'] = input_record['error_raw_millidb']
            if decision['reason_code'] in RADIO_RX_ERROR_REASONS:
                decision['error_db'] = _optional_milli_db(input_record['error_raw_millidb'])
            joined += 1
    return joined


def _unpack_frame_slot(value):
    if value == INT64_MIN:
        return None, None
    return value // 1000, value % 1000


def _unpack_tx_frame_slot(value):
    if value < 0:
        return None, None
    return _unpack_frame_slot(value)


def _decode_ue_tx_resource(channel, value):
    empty = dict(resource_raw=None, resource_first=None, resource_count=None,
                 start_symbol=None, symbol_count=None, detail_0=None, detail_1=None)
    if value == INT64_MIN:
        return empty
    resource = value & UINT64_MASK
    common = dict(resource_raw=resource)
    if channel == 1:
        return dict(**common,
                    resource_first=(resource >> 32) & 0xffff,
                    resource_count=(resource >> 16) & 0xff,
                    start_symbol=(resource >> 24) & 0xff,
                    symbol_count=None,
                    detail_0=(resource >> 8) & 0xff,
                    detail_1=resource & 0xff)
    if channel == 2:
        return dict(**common,
                    resource_first=resource & 0xffff,
                    resource_count=(resource >> 16) & 0xffff,
                    start_symbol=(resource >> 32) & 0xff,
                    symbol_count=(resource >> 40) & 0xff,
                    detail_0=(resource >> 48) & 0xff,
                    detail_1=(resource >> 56) & 0xff)
    if channel == 3:
        return dict(**common,
                    resource_first=resource & 0xffff,
                    resource_count=(resource >> 16) & 0xffff,
                    start_symbol=(resource >> 32) & 0xff,
                    symbol_count=(resource >> 40) & 0xff,
                    detail_0=(resource >> 48) & 0xff,
                    detail_1=(resource >> 56) & 0xff)
    if channel == 4:
        return dict(**common,
                    resource_first=resource & 0xffff,
                    resource_count=(resource >> 16) & 0xffff,
                    start_symbol=(resource >> 32) & 0xff,
                    symbol_count=(resource >> 40) & 0xff,
                    detail_0=(resource >> 48) & 0xff,
                    detail_1=(resource >> 56) & 0xff)
    return dict(**common, resource_first=None, resource_count=None, start_symbol=None,
                symbol_count=None, detail_0=None, detail_1=None)


def decode_tx_reference_event(event):
    """Return typed ID 43--44 payload data, or None for another numeric event."""
    if event['event'] == UE_TX_POWER_REQUEST:
        frame, slot = _unpack_frame_slot(event['b'])
        return {
            'record_type': 'ue_tx_power_request',
            'ue': event['a'],
            'frame': frame,
            'slot': slot,
            'channel_code': event['c'],
            'channel': _enum_name(UE_TX_CHANNEL_NAMES, event['c']),
            'requested_power_dbm': _optional_int64(event['d']),
            'generator_reference': _optional_int64(event['e']),
            **_decode_ue_tx_resource(event['c'], event['f']),
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
        }
    if event['event'] == GNB_TX_REFERENCE:
        frame, slot = _unpack_frame_slot(event['a'])
        resource = event['f'] & UINT64_MASK if event['f'] != INT64_MIN else None
        return {
            'record_type': 'gnb_tx_reference',
            'frame': frame,
            'slot': slot,
            'configured_ss_pbch_power_dbm': _optional_int64(event['b']),
            'tx_amp': _optional_int64(event['c']),
            'ssb_index': _optional_int64(event['d']),
            'ssb_start_symbol': _optional_int64(event['e']),
            'antenna_port': resource & 0xffff if resource is not None else None,
            'beam_index': (resource >> 16) & 0xffff if resource is not None else None,
            'ssb_start_subcarrier': resource >> 32 if resource is not None else None,
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
        }
    return None


def decode_radio_tx_power_event(event):
    """Return typed ID 49--52 TX power evidence without cross-record joins."""
    event_id = event['event']
    channel = event['a']
    frame, slot = _unpack_tx_frame_slot(event['b'])
    common = {
        'thread_ring': event['ring'],
        'channel_code': channel,
        'channel': _enum_name(UE_TX_CHANNEL_NAMES, channel),
        'frame_slot_raw': event['b'],
        'frame': frame,
        'slot': slot,
        '_frame_slot_raw': event['b'],
    }
    if event_id == RADIO_TX_POWER:
        flags = event['c'] & UINT64_MASK
        status_code = flags & 0xff
        status_ok = status_code == 0
        return {
            'record_type': 'power',
            'power_sequence': event['sequence'],
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
            'status_flags_raw': flags,
            'status_code': status_code,
            'status': _enum_name(RADIO_TX_POWER_STATUS_NAMES, status_code),
            'status_unknown_flag_bits': flags & ~RADIO_TX_POWER_KNOWN_STATUS_MASK,
            'applied': bool(flags & (1 << 8)),
            'requested_power_dbm': _optional_milli_db(event['d']),
            'estimated_output_power_dbm': _optional_milli_db(event['e']) if status_ok else None,
            'amplitude_coefficient_q30': _optional_int64(event['f']) if status_ok else None,
            'sample_join_status': 'missing',
            'quality_join_status': 'missing',
            **common,
        }
    if event_id == RADIO_TX_POWER_SAMPLES:
        packed = event['f'] & UINT64_MASK
        return {
            'record_type': 'samples',
            'sample_sequence': event['sequence'],
            'sample_recorder_mono_ns': event['mono_ns'],
            'sample_recorder_realtime_ns': event['realtime_ns'],
            'sample_count': _optional_int64(event['c']),
            'input_energy': _optional_int64(event['d']),
            '_output_energy_raw': event['e'],
            'input_peak_component': packed >> 32,
            'output_peak_component': packed & 0xffffffff,
            **common,
        }
    if event_id == RADIO_TX_POWER_QUALITY:
        return {
            'record_type': 'quality',
            'quality_sequence': event['sequence'],
            'quality_recorder_mono_ns': event['mono_ns'],
            'quality_recorder_realtime_ns': event['realtime_ns'],
            '_quantization_power_error_raw_millidb': event['c'],
            '_quantization_evm_raw_ppb': event['d'],
            'profile_uncertainty_raw_millidb': event['e'],
            'profile_uncertainty_db': _optional_milli_db(event['e']),
            'component_full_scale': _optional_int64(event['f']),
            **common,
        }
    if event_id == RADIO_TX_REJECT:
        return {
            'record_type': 'reject',
            'sequence': event['sequence'],
            'radio': event['a'],
            'frame_slot_raw': event['b'],
            'frame': frame,
            'slot': slot,
            'channel_code': event['c'],
            'channel': _enum_name(RADIO_TX_REJECT_CHANNEL_NAMES, event['c']),
            'reason_code': event['d'],
            'reason': _enum_name(RADIO_TX_REJECT_REASON_NAMES, event['d']),
            'actuation_requested_raw': event['e'],
            'actuation_requested': _optional_bool(event['e']),
            'recorder_mono_ns': event['mono_ns'],
            'recorder_realtime_ns': event['realtime_ns'],
        }
    return None


def _radio_tx_power_context_key(record):
    if record['_frame_slot_raw'] < 0:
        return None
    return record['thread_ring'], record['channel_code'], record['_frame_slot_raw']


def _join_radio_tx_sample(power, sample):
    power.update(sample_join_status='joined',
                 sample_source_file=sample['source_file'],
                 sample_source_line=sample['source_line'],
                 sample_sequence=sample['sample_sequence'],
                 sample_recorder_mono_ns=sample['sample_recorder_mono_ns'],
                 sample_recorder_realtime_ns=sample['sample_recorder_realtime_ns'],
                 sample_count=sample['sample_count'],
                 input_energy=sample['input_energy'],
                 input_peak_component=sample['input_peak_component'],
                 output_peak_component=sample['output_peak_component'],
                 output_energy=_optional_int64(sample['_output_energy_raw']) if power['status_code'] == 0 else None)


def _join_radio_tx_quality(power, quality):
    status_ok = power['status_code'] == 0
    power.update(quality_join_status='joined',
                 quality_source_file=quality['source_file'],
                 quality_source_line=quality['source_line'],
                 quality_sequence=quality['quality_sequence'],
                 quality_recorder_mono_ns=quality['quality_recorder_mono_ns'],
                 quality_recorder_realtime_ns=quality['quality_recorder_realtime_ns'],
                 quantization_power_error_raw_millidb=quality['_quantization_power_error_raw_millidb'],
                 quantization_power_error_db=(_optional_milli_db(quality['_quantization_power_error_raw_millidb'])
                                              if status_ok else None),
                 quantization_evm_raw_ppb=quality['_quantization_evm_raw_ppb'],
                 quantization_evm_ppb=(_optional_int64(quality['_quantization_evm_raw_ppb']) if status_ok else None),
                 profile_uncertainty_raw_millidb=quality['profile_uncertainty_raw_millidb'],
                 profile_uncertainty_db=quality['profile_uncertainty_db'],
                 component_full_scale=quality['component_full_scale'])


class _SequenceOwners:
    """Keep one byte per sequence in sparse pages. Zero is absent, 255 is ambiguous."""
    def __init__(self):
        self.pages = {}

    def add(self, sequence, ring):
        page, index = divmod(sequence, 256)
        if page not in self.pages:
            self.pages[page] = bytearray(256)
        data = self.pages[page]
        data[index] = ring + 1 if not data[index] and 0 <= ring < 64 else 255

    def get(self, sequence):
        page, index = divmod(sequence, 256)
        data = self.pages.get(page)
        return data[index] - 1 if data and 1 <= data[index] <= 64 else None


def _proven_tx_group(power, sample, quality, sequence_owners):
    sequences = (power['power_sequence'], sample['sample_sequence'], quality['quality_sequence'])
    first, middle, last = sequences
    # Bound proof work even on corrupt or extremely separated sequence values.
    if not (0 <= first < middle < last and last - first < 256):
        return False
    if not (power['recorder_mono_ns'] <= sample['sample_recorder_mono_ns'] <= quality['quality_recorder_mono_ns']):
        return False
    ring = power['thread_ring']
    for sequence in range(first, last + 1):
        owner = sequence_owners.get(sequence)
        if owner is None or (owner == ring) != (sequence in sequences):
            return False
    return True


def _join_radio_tx_power_evidence(powers, samples, qualities, sequence_owners):
    """Join only a complete synchronous ID 49 -> 50 -> 52 emission group."""
    grouped = {}
    for record in [*powers, *samples, *qualities]:
        key = _radio_tx_power_context_key(record)
        if key is not None:
            grouped.setdefault(key, []).append(record)

    samples_joined = 0
    qualities_joined = 0
    for records in grouped.values():
        ordered = sorted(records,
                         key=lambda record: (record['power_sequence'] if record['record_type'] == 'power'
                                             else record['sample_sequence'] if record['record_type'] == 'samples'
                                             else record['quality_sequence']))
        sequences = [record['power_sequence'] if record['record_type'] == 'power'
                     else record['sample_sequence'] if record['record_type'] == 'samples'
                     else record['quality_sequence'] for record in ordered]
        power_positions = [index for index, record in enumerate(ordered) if record['record_type'] == 'power']
        if any(sequences[index] >= sequences[index + 1] for index in range(len(sequences) - 1)):
            for position in power_positions:
                ordered[position]['sample_join_status'] = 'ambiguous'
                ordered[position]['quality_join_status'] = 'ambiguous'
            continue

        for index, position in enumerate(power_positions):
            next_position = power_positions[index + 1] if index + 1 < len(power_positions) else len(ordered)
            power = ordered[position]
            interval = ordered[position + 1:next_position]
            matching_samples = [record for record in interval if record['record_type'] == 'samples']
            matching_qualities = [record for record in interval if record['record_type'] == 'quality']
            complete_group = (len(matching_samples) == 1
                              and len(matching_qualities) == 1
                              and _proven_tx_group(power, matching_samples[0], matching_qualities[0], sequence_owners))
            if complete_group:
                _join_radio_tx_sample(power, matching_samples[0])
                _join_radio_tx_quality(power, matching_qualities[0])
                span = matching_qualities[0]['quality_sequence'] - power['power_sequence'] + 1
                power.update(evidence_group_sequence_span=span, evidence_interleaved_events=span - 3,
                             evidence_join_basis='global_consecutive' if span == 3 else 'complete_cross_ring_coverage')
                samples_joined += 1
                qualities_joined += 1
            elif matching_samples or matching_qualities:
                # A later same-context sidecar is indistinguishable from a dropped
                # ID 49 header without this complete producer emission sequence.
                power['sample_join_status'] = 'ambiguous'
                power['quality_join_status'] = 'ambiguous'
    return samples_joined, qualities_joined


def _write_radio_tx_power_outputs(output, powers, samples, qualities, rejects, sequence_owners, check_space=None):
    samples_joined, qualities_joined = _join_radio_tx_power_evidence(powers, samples, qualities, sequence_owners)
    _write_csv(output / 'radio_tx_power.csv', RADIO_TX_POWER_FIELDS, powers, check_space=check_space)
    _write_csv(output / 'radio_tx_rejects.csv', RADIO_TX_REJECT_FIELDS, rejects, check_space=check_space)
    return samples_joined, qualities_joined


def _write_radio_tx_level_output(output, events, check_space=None):
    """A whole selected buffer, not active-symbol power or proof of RF emission."""
    levels = [e for e in events if e['event'] == 47]
    groups = {}
    for event in events:
        key = (event['ring'], event['a'], event['b'], event['c'])
        groups.setdefault(key, []).append(event)
    rows = []
    joined = 0
    for event in levels:
        count, full_scale, energy = event['c'], event['d'], event['e']
        packed = event['f'] & UINT64_MASK
        peak, over_range = packed >> 32, packed & 0xffffffff
        valid = (0 < count <= 65536 and 0 < full_scale <= 32768 and 0 <= peak <= 32768
                 and peak * peak <= energy <= 2 * count * peak * peak
                 and 0 <= over_range <= 2 * count and (over_range == 0 or peak >= full_scale))
        mean = energy / (count * full_scale * full_scale) if valid else None
        row = dict(source_file=event['source_file'], source_line=event['source_line'],
                   radio=event['a'], thread_ring=event['ring'], sequence=event['sequence'],
                   recorder_mono_ns=event['mono_ns'], sample_start_ticks=event['b'], sample_count=count,
                   component_full_scale=full_scale, sum_squared_components=energy,
                   peak_component=peak, over_range_components=over_range, level_valid=valid,
                   mean_power_fs=mean, mean_power_dbfs=10 * math.log10(mean) if mean else None,
                   peak_component_dbfs=20 * math.log10(peak/full_scale) if valid and peak else None,
                   state_joined=False, backend_return_samples=None, tx_readback_db=None, settings_generation=None)
        candidates = groups[(event['ring'], event['a'], event['b'], event['c'])]
        if len(candidates) == 2:
            metadata = next((e for e in candidates if e['event'] == 48 and e['sequence'] > event['sequence']), None)
            if metadata is not None:
                row.update(state_joined=True, backend_return_samples=metadata['d'],
                           tx_readback_db=_optional_milli_db(metadata['e']),
                           settings_generation=_optional_int64(metadata['f']))
                joined += 1
        rows.append(row)
    fields = ['source_file', 'source_line', 'radio', 'thread_ring', 'sequence', 'recorder_mono_ns',
              'sample_start_ticks', 'sample_count', 'component_full_scale', 'sum_squared_components',
              'peak_component', 'over_range_components', 'level_valid', 'mean_power_fs', 'mean_power_dbfs',
              'peak_component_dbfs', 'state_joined', 'backend_return_samples', 'tx_readback_db', 'settings_generation']
    _write_csv(output / 'radio_tx_level.csv', fields, rows, check_space=check_space)
    return len(rows), joined


def decode_ue_tx_control(event):
    if event['event'] != 53:
        return None
    return {
        'source_file': event['source_file'], 'source_line': event['source_line'],
        'thread_ring': event['ring'], 'sequence': event['sequence'],
        'recorder_mono_ns': event['mono_ns'], 'recorder_realtime_ns': event['realtime_ns'],
        'channel': _enum_name(UE_TX_CHANNEL_NAMES, event['a']),
        'frame_slot_raw': event['b'], 'frame': event['b'] // 1000 if event['b'] >= 0 else None,
        'slot': event['b'] % 1000 if event['b'] >= 0 else None,
        'ssb_pathloss_db': event['c'], 'adjustment_state_after_db': event['d'],
        'provided_tpc_delta_db': event['e'], 'configured_network_pmax_dbm': _optional_int64(event['f']),
    }


def decode_ue_pathloss_state(event):
    if event['event'] != 54:
        return None
    available = event['a']
    if available not in (0, 1):
        raise ValueError('invalid pathloss availability flag')
    pathloss = _optional_int64(event['e'])
    rsrp = _optional_int64(event['c'])
    if available and (pathloss is None or not 0 <= pathloss <= 32767 or rsrp is None):
        raise ValueError('available pathloss lacks valid measurement')
    if not available and pathloss is not None:
        raise ValueError('unavailable pathloss has a numeric value')
    return {
        'source_file': event['source_file'], 'source_line': event['source_line'],
        'thread_ring': event['ring'], 'sequence': event['sequence'],
        'recorder_mono_ns': event['mono_ns'], 'recorder_realtime_ns': event['realtime_ns'],
        'available': bool(available), 'ssb_index': event['b'], 'rsrp_dbm': rsrp,
        'ssb_reference_dbm': event['d'], 'ssb_pathloss_db': pathloss, 'mac_state': event['f'],
    }


def decode_ue_ssb_measurement(event):
    if event['event'] not in (55, 56):
        return None
    row = {key: event[key] for key in ('source_file', 'source_line')}
    row.update(thread_ring=event['ring'], sequence=event['sequence'],
               recorder_mono_ns=event['mono_ns'], recorder_realtime_ns=event['realtime_ns'])
    if event['event'] == 56:
        counts = event['f'] & UINT64_MASK
        row.update(record_type='context', generation=event['a'],
                   first_sample_ticks=_optional_int64(event['b']), end_sample_ticks=_optional_int64(event['c']),
                   reported_rx_gain_db=_optional_milli_db(event['d']), peak_component_dbfs=_optional_milli_db(event['e']),
                   sampled_components=counts & 0xffffffff, near_rail_components=counts >> 32)
        return row
    flags = event['f'] & UINT64_MASK
    accepted = bool(flags & 128)
    pbch_checked = bool(flags & 256)
    pbch_success = bool(flags & 512)
    pbch_confirmation_required = bool(flags & 1024)
    rsrp = _optional_int64(event['e'])
    if accepted != (rsrp is not None) or not 0 <= event['d'] <= 0xffffffff:
        raise ValueError('inconsistent SSB measurement acceptance or raw energy')
    if pbch_success and not pbch_checked:
        raise ValueError('SSB PBCH success without a decode check')
    if accepted and pbch_confirmation_required and not (pbch_checked and pbch_success):
        raise ValueError('SSB accepted without required PBCH confirmation')
    row.update(record_type='measurement', frame_slot_raw=event['a'],
               frame=event['a'] // 1000 if event['a'] >= 0 else None,
               slot=event['a'] % 1000 if event['a'] >= 0 else None,
               ssb_index=event['b'], generation=event['c'], raw_sss_mean_energy=event['d'],
               accepted=accepted, accepted_rsrp_dbm=rsrp, flags_raw=flags, unknown_flag_bits=flags & ~2047,
               context_present=bool(flags & 1), context_gain_valid=bool(flags & 2),
               context_level_valid=bool(flags & 4), generation_current=bool(flags & 8),
               gain_normalization_eligible=bool(flags & 16), noise_checked=bool(flags & 32),
               noise_current=bool(flags & 64), pbch_checked=pbch_checked, pbch_success=pbch_success,
               pbch_confirmation_required=pbch_confirmation_required, context_join_status='missing')
    return row


def _write_ue_ssb_measurements(output, measurements, contexts, check_space=None):
    by_sequence = {}
    headers = {}
    for context in contexts:
        by_sequence.setdefault((context['thread_ring'], context['sequence']), []).append(context)
    for row in measurements:
        key = (row['thread_ring'], row['sequence'])
        headers[key] = headers.get(key, 0) + 1
    joined = 0
    context_fields = ['first_sample_ticks', 'end_sample_ticks', 'reported_rx_gain_db',
                      'peak_component_dbfs', 'sampled_components', 'near_rail_components']
    for row in measurements:
        key = (row['thread_ring'], row['sequence'])
        candidates = by_sequence.get((row['thread_ring'], row['sequence'] + 1), [])
        if not candidates:
            continue
        row['context_join_status'] = 'ambiguous'
        if headers[key] != 1 or len(candidates) != 1:
            continue
        context = candidates[0]
        if context['generation'] != row['generation'] or context['recorder_mono_ns'] < row['recorder_mono_ns']:
            continue
        row.update({field: context[field] for field in context_fields})
        row.update(context_join_status='joined', context_source_file=context['source_file'],
                   context_source_line=context['source_line'], context_sequence=context['sequence'])
        joined += 1
    common = ['source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns']
    fields = common + ['frame_slot_raw', 'frame', 'slot', 'ssb_index', 'generation', 'raw_sss_mean_energy',
                       'accepted', 'accepted_rsrp_dbm', 'flags_raw', 'unknown_flag_bits', 'context_present',
                       'context_gain_valid', 'context_level_valid', 'generation_current', 'gain_normalization_eligible',
                       'noise_checked', 'noise_current', 'pbch_checked', 'pbch_success',
                       'pbch_confirmation_required', 'context_join_status', 'context_source_file',
                       'context_source_line', 'context_sequence'] + context_fields
    _write_csv(output / 'ue_ssb_measurements.csv', fields, measurements, check_space=check_space)
    _write_csv(output / 'ue_ssb_measurement_contexts.csv', common + ['generation'] + context_fields, contexts, check_space=check_space)
    return joined


def _write_csv(path, fields, rows, check_space=None):
    if check_space is not None:
        check_space()
    with path.open('w', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            if check_space is not None and index % 1024 == 0:
                check_space()
            writer.writerow({field: row.get(field) for field in fields})


def _write_radio_outputs(output, results, times, levels, check_space=None):
    results_by_key = {}
    times_by_key = {}
    for result in results:
        results_by_key.setdefault((result['radio'], result['generation']), []).append(result)
    for time in times:
        times_by_key.setdefault((time['radio'], time['generation']), []).append(time)

    for result in results:
        key = (result['radio'], result['generation'])
        candidates = times_by_key.get(key, [])
        # A generation can have failed/retried requests. Without a one-to-one key,
        # ordering does not prove which timing record belongs to which result.
        if len(results_by_key[key]) != 1 or len(candidates) != 1:
            continue
        timing = candidates[0]
        result['time_metadata_joined'] = True
        result['time_valid_flags'] = timing['valid_flags']
        result['time_unknown_valid_flags'] = timing['unknown_valid_flags']
        result['request_id'] = timing['request_id']
        if result['operation_code'] in (RADIO_GAIN_SET_RX, RADIO_GAIN_SET_TX) and timing['request_id'] != 0:
            result['requested_gain_db'] = _optional_milli_db(result['_requested_gain_mdb'])
        if result['device_time_valid'] and timing['device_time_valid']:
            result['begin_device_ticks'] = timing['begin_device_ticks']
            result['end_device_ticks'] = timing['end_device_ticks']

    _write_csv(output / 'radio_gain.csv', RADIO_GAIN_FIELDS, results, check_space=check_space)
    _write_csv(output / 'radio_rx_level.csv', RADIO_RX_LEVEL_FIELDS, levels, check_space=check_space)


def _write_radio_rx_decision_output(output, decisions, inputs, check_space=None):
    joined = _join_radio_rx_decision_inputs(decisions, inputs)
    _write_csv(output / 'radio_rx_decisions.csv', RADIO_RX_DECISION_FIELDS, decisions, check_space=check_space)
    return joined


def _write_tx_reference_outputs(output, ue_records, gnb_records, check_space=None):
    _write_csv(output / 'ue_tx_power.csv', UE_TX_POWER_FIELDS, ue_records, check_space=check_space)
    _write_csv(output / 'gnb_tx_reference.csv', GNB_TX_REFERENCE_FIELDS, gnb_records, check_space=check_space)


def _timing_rows(path):
    # The CSV header depends on which events occurred. Once it is known,
    # read back the raw columns instead of keeping every decoded row in RAM.
    with path.open(newline='') as source:
        rows = csv.reader(source)
        next(rows)
        for row in rows:
            if int(row[3]) in TIMING_LAYOUTS:
                event = dict(zip(FIELDS[3:], map(int, row[3:])))
                yield decode_radio_timing(dict(event, source_file=row[0], source_line=int(row[1])))


def decode(directory, output, check_space=None):
    paths = list(directory.glob('oai-flight-recorder-*.ndjson'))
    if not paths:
        raise ValueError('expected recorder files from one process')
    identities = []
    slots = set()
    for path in paths:
        match = re.fullmatch(r'oai-flight-recorder-([0-9]+-[0-9a-f]{16})-([0-9]+)\.ndjson', path.name)
        if match is None or match[2] in slots:
            raise ValueError('invalid recorder filename or duplicate file slot')
        identities.append(match[1])
        slots.add(match[2])
    if len(set(identities)) != 1:
        raise ValueError('mixed process/capture identities; decode each run separately')
    paths.sort(key=lambda path: int(path.stem.rsplit('-', 1)[1]))
    if check_space is not None:
        check_space()
    output.mkdir(parents=True, exist_ok=True)
    result = dict(files=len(paths), events=0, invalid_lines=0, unsupported_schema=0,
                  async_repeat_summaries=0, async_repeated_records=0,
                  footers=[], health=[], retention=[], event_counts={})
    recorder_observations = {name: {} for name in ('ring_health', 'event_loss', 'writer_health', 'sampling_health')}
    result['sampling_config'] = []
    # Global sequence ownership proves gaps are retained events from other rings.
    # A duplicate is explicitly ambiguous, even if both copies name the same ring.
    sequence_owners = _SequenceOwners()
    radio_results = []
    radio_times = []
    radio_levels = []
    radio_rx_decisions = []
    radio_rx_decision_inputs = []
    radio_rx_peak_envelopes = []
    ue_tx_power_records = []
    ue_tx_control_records = []
    ue_pathloss_state_records = []
    ue_ssb_measurements = []
    ue_ssb_contexts = []
    gnb_tx_reference_records = []
    radio_tx_power_records = []
    radio_tx_power_samples = []
    radio_tx_power_qualities = []
    radio_tx_rejects = []
    radio_tx_level_events = []
    relative_tx_records = []
    result.update(gnb_prach_records=0, gnb_prach_decisions=0, radio_timing_records=0)
    timing_columns = set()
    repeat_fields = ('ring', 'device', 'code', 'channel', 'flags', 'repeat_count', 'sequence_first', 'sequence_last',
                     'mono_first_ns', 'mono_last_ns', 'device_ticks_first', 'device_ticks_last')
    with (output / 'events.csv').open('w', newline='') as dst, \
            (output / 'radio_tx_async_repeats.csv').open('w', newline='') as repeats, \
            (output / 'gnb_prach.csv').open('w', newline='') as prach_file:
        prach_writer = csv.DictWriter(prach_file, fieldnames=GNB_PRACH_FIELDS)
        prach_writer.writeheader()
        writer = csv.DictWriter(dst, fieldnames=FIELDS)
        writer.writeheader()
        repeat_writer = csv.DictWriter(repeats, fieldnames=('source_file', 'source_line', *repeat_fields))
        repeat_writer.writeheader()
        for path in paths:
            with path.open('rb') as source:
                number = 0
                while True:
                    line = source.readline(4097)
                    if not line:
                        break
                    number += 1
                    if check_space is not None and number % 1024 == 1:
                        check_space()
                    if len(line) > 4096 or not line.endswith(b'\n'):
                        result['invalid_lines'] += 1
                        while line and not line.endswith(b'\n'):
                            line = source.readline(4097)
                        continue
                    try:
                        obj = json.loads(line)
                        if not isinstance(obj, dict):
                            raise ValueError()
                        if (obj.get('schema') != 'oai.flight_recorder' or type(obj.get('version')) is not int
                                or obj['version'] != 1):
                            result['unsupported_schema'] += 1
                            continue
                        kind = obj.get('kind')
                        if kind == 'event':
                            values = {k: obj[k] for k in FIELDS[3:]}
                            if any(type(v) is not int for v in values.values()):
                                raise ValueError()
                            sequence, ring = values['sequence'], values['ring']
                            sequence_owners.add(sequence, ring)
                            name = NAMES.get(obj['event'], 'UNKNOWN')
                            writer.writerow(dict(source_file=path.name, source_line=number, name=name, **values))
                            result['events'] += 1
                            result['event_counts'][name] = result['event_counts'].get(name, 0) + 1
                            decoded = decode_radio_gain_event(values)
                            if decoded is not None:
                                decoded['source_file'] = path.name
                                decoded['source_line'] = number
                                if decoded['record_type'] == 'result':
                                    radio_results.append(decoded)
                                elif decoded['record_type'] == 'time':
                                    radio_times.append(decoded)
                                else:
                                    radio_levels.append(decoded)
                            rx_decoded = decode_radio_rx_decision_event(values)
                            if rx_decoded is not None:
                                rx_decoded['source_file'] = path.name
                                rx_decoded['source_line'] = number
                                if rx_decoded['record_type'] == 'decision':
                                    radio_rx_decisions.append(rx_decoded)
                                else:
                                    radio_rx_decision_inputs.append(rx_decoded)
                            envelope = decode_radio_rx_peak_envelope(dict(values, source_file=path.name, source_line=number))
                            if envelope is not None:
                                radio_rx_peak_envelopes.append(envelope)
                            tx_decoded = decode_tx_reference_event(values)
                            if tx_decoded is not None:
                                tx_decoded['source_file'] = path.name
                                tx_decoded['source_line'] = number
                                if tx_decoded['record_type'] == 'ue_tx_power_request':
                                    ue_tx_power_records.append(tx_decoded)
                                else:
                                    gnb_tx_reference_records.append(tx_decoded)
                            tx_power_decoded = decode_radio_tx_power_event(values)
                            if tx_power_decoded is not None:
                                tx_power_decoded['source_file'] = path.name
                                tx_power_decoded['source_line'] = number
                                if tx_power_decoded['record_type'] == 'power':
                                    radio_tx_power_records.append(tx_power_decoded)
                                elif tx_power_decoded['record_type'] == 'samples':
                                    radio_tx_power_samples.append(tx_power_decoded)
                                elif tx_power_decoded['record_type'] == 'quality':
                                    radio_tx_power_qualities.append(tx_power_decoded)
                                else:
                                    radio_tx_rejects.append(tx_power_decoded)
                            control = decode_ue_tx_control(dict(values, source_file=path.name, source_line=number))
                            if control is not None:
                                ue_tx_control_records.append(control)
                            pathloss_state = decode_ue_pathloss_state(dict(values, source_file=path.name, source_line=number))
                            if pathloss_state is not None:
                                ue_pathloss_state_records.append(pathloss_state)
                            ssb = decode_ue_ssb_measurement(dict(values, source_file=path.name, source_line=number))
                            if ssb is not None:
                                (ue_ssb_measurements if ssb['record_type'] == 'measurement' else ue_ssb_contexts).append(ssb)
                            relative = decode_relative_tx(dict(values, source_file=path.name, source_line=number))
                            if relative is not None:
                                relative_tx_records.append(relative)
                            prach = decode_gnb_prach(dict(values, source_file=path.name, source_line=number))
                            if prach is not None:
                                prach_writer.writerow(prach)
                                result['gnb_prach_records'] += 1
                                result['gnb_prach_decisions'] += prach['record_type'] == 'decision'
                            timing = decode_radio_timing(dict(values, source_file=path.name, source_line=number))
                            if timing is not None:
                                timing_columns.update(timing)
                                result['radio_timing_records'] += 1
                            if values['event'] in (47, 48):
                                radio_tx_level_events.append(dict(values, source_file=path.name, source_line=number))
                        elif kind == 'async_repeat_summary':
                            values = {key: obj[key] for key in repeat_fields}
                            if (any(type(value) is not int for value in values.values())
                                    or obj.get('event') != 74 or obj.get('payload_truncated') != 0
                                    or not 0 <= values['ring'] < 64 or values['repeat_count'] <= 0
                                    or not 0 < values['sequence_first'] <= values['sequence_last']
                                    or values['repeat_count'] > values['sequence_last'] - values['sequence_first'] + 1
                                    or not 0 <= values['mono_first_ns'] <= values['mono_last_ns']):
                                raise ValueError()
                            repeat_writer.writerow(dict(source_file=path.name, source_line=number, **values))
                            result['async_repeat_summaries'] += 1
                            result['async_repeated_records'] += values['repeat_count']
                        elif kind == 'sampling_config':
                            if (obj.get('detail_mode') not in ('balanced', 'full')
                                    or any(type(obj.get(k)) is not int or obj[k] < 0
                                           for k in ('selection_period', 'warmup_opportunities', 'groups', 'key_mix_version'))):
                                raise ValueError()
                            if len(result['sampling_config']) < 64:
                                result['sampling_config'].append(obj)
                        elif kind in recorder_observations:
                            snapshot = obj.get('snapshot_mono_ns')
                            if type(snapshot) is not int or (snapshot < 0 and snapshot != INT64_MIN):
                                raise ValueError()
                            ring = obj.get('ring')
                            if kind != 'writer_health' and (type(ring) is not int or not 0 <= ring < 64):
                                raise ValueError()
                            key = (ring,)
                            if kind == 'sampling_health':
                                group = obj.get('group')
                                if (type(group) is not int or not 1 <= group <= 32
                                        or obj.get('detail_mode') not in ('balanced', 'full')
                                        or any(type(obj.get(k)) is not int or obj[k] < 0
                                               for k in ('evaluated', 'retained', 'reduced', 'selection_period'))
                                        or obj['evaluated'] != obj['retained'] + obj['reduced']):
                                    raise ValueError()
                                key = (ring, group)
                            elif kind == 'event_loss':
                                event = obj.get('event')
                                if (type(event) is not int or event not in range(256) and event != 0xffffffff
                                        or any(type(obj.get(k)) is not int or obj[k] < 0
                                               for k in ('dropped_reserved', 'dropped_capacity'))):
                                    raise ValueError()
                                key = (ring, event)
                            # These are cumulative snapshots, never additional
                            # losses to sum into the authoritative process footer.
                            old = recorder_observations[kind].get(key)
                            if old is None or snapshot >= old['snapshot_mono_ns']:
                                recorder_observations[kind][key] = obj
                        elif kind in ('capture_footer', 'health', 'capture_health', 'file_begin'):
                            if kind == 'capture_footer':
                                required = ('clean', 'writer_errors', 'dropped_ring_full', 'dropped_no_slot',
                                            'no_slot_threads', 'invalid_timestamp_records', 'payload_truncated', 'rings_assigned')
                                if any(type(obj.get(k)) is not int or obj[k] < 0 for k in required):
                                    raise ValueError()
                                if obj['clean'] != 1 or obj['writer_errors'] != 0 or obj['rings_assigned'] > 64:
                                    raise ValueError()
                            numeric = {k: v for k, v in obj.items() if type(v) is int}
                            key = 'footers' if kind == 'capture_footer' else 'retention' if kind == 'file_begin' else 'health'
                            if len(result[key]) < 10000:
                                result[key].append(numeric)
                    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                        result['invalid_lines'] += 1
    _write_radio_outputs(output, radio_results, radio_times, radio_levels, check_space=check_space)
    rx_decision_inputs_joined = _write_radio_rx_decision_output(output, radio_rx_decisions, radio_rx_decision_inputs, check_space=check_space)
    _write_tx_reference_outputs(output, ue_tx_power_records, gnb_tx_reference_records, check_space=check_space)
    result['radio_tx_power_samples_joined'], result['radio_tx_power_qualities_joined'] = _write_radio_tx_power_outputs(
        output, radio_tx_power_records, radio_tx_power_samples, radio_tx_power_qualities, radio_tx_rejects, sequence_owners, check_space=check_space)
    result['radio_tx_levels'], result['radio_tx_level_states_joined'] = _write_radio_tx_level_output(output, radio_tx_level_events, check_space=check_space)
    result['radio_gain_results'] = len(radio_results)
    result['radio_gain_time_metadata'] = len(radio_times)
    result['radio_rx_levels'] = len(radio_levels)
    result['radio_rx_decisions'] = len(radio_rx_decisions)
    result['radio_rx_decision_inputs'] = len(radio_rx_decision_inputs)
    result['radio_rx_decision_inputs_joined'] = rx_decision_inputs_joined
    peak_fields = ['source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns',
                   'source_code', 'source', 'generation', 'context_end_sample_ticks',
                   'retained_peak_at_current_gain_dbfs', 'reported_rx_gain_db', 'peak_release_db_per_second']
    _write_csv(output / 'radio_rx_peak_envelope.csv', peak_fields, radio_rx_peak_envelopes, check_space=check_space)
    result['radio_rx_peak_envelopes'] = len(radio_rx_peak_envelopes)
    control_fields = ['source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns',
                      'channel', 'frame_slot_raw', 'frame', 'slot', 'ssb_pathloss_db', 'adjustment_state_after_db',
                      'provided_tpc_delta_db', 'configured_network_pmax_dbm']
    _write_csv(output / 'ue_tx_control.csv', control_fields, ue_tx_control_records, check_space=check_space)
    result['ue_tx_control_records'] = len(ue_tx_control_records)
    pathloss_fields = ['source_file', 'source_line', 'thread_ring', 'sequence', 'recorder_mono_ns', 'recorder_realtime_ns',
                       'available', 'ssb_index', 'rsrp_dbm', 'ssb_reference_dbm', 'ssb_pathloss_db', 'mac_state']
    _write_csv(output / 'ue_pathloss_state.csv', pathloss_fields, ue_pathloss_state_records, check_space=check_space)
    result['ue_pathloss_state_records'] = len(ue_pathloss_state_records)
    result['ue_ssb_contexts_joined'] = _write_ue_ssb_measurements(output, ue_ssb_measurements, ue_ssb_contexts, check_space=check_space)
    result['ue_ssb_measurements'] = len(ue_ssb_measurements)
    result['ue_ssb_measurement_contexts'] = len(ue_ssb_contexts)
    result['ue_tx_power_requests'] = len(ue_tx_power_records)
    result['gnb_tx_references'] = len(gnb_tx_reference_records)
    result['radio_tx_powers'] = len(radio_tx_power_records)
    result['radio_tx_power_samples'] = len(radio_tx_power_samples)
    result['radio_tx_power_qualities'] = len(radio_tx_power_qualities)
    result['radio_tx_rejects'] = len(radio_tx_rejects)
    _write_csv(output / 'relative_tx.csv', RELATIVE_TX_FIELDS, relative_tx_records, check_space=check_space)
    result['relative_tx_records'] = len(relative_tx_records)
    result['relative_tx_erasures'] = sum(r['record_type'] == 'erasure' for r in relative_tx_records)
    timing_fields = ['source_file', 'source_line', 'event', 'name', 'ring', 'sequence', 'mono_ns', 'realtime_ns']
    timing_fields += sorted(timing_columns - set(timing_fields))
    timing_rows = _timing_rows(output / 'events.csv') if timing_columns else ()
    _write_csv(output / 'radio_timing.csv', timing_fields, timing_rows, check_space=check_space)
    result['clean_footer_observed'] = len(result['footers']) == 1
    result['recorder_observations'] = {kind: list(rows.values()) for kind, rows in recorder_observations.items()}
    result['ordering'] = 'file order only; compare per-boot monotonic times, never assume continuous UTC'
    if check_space is not None:
        check_space()
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recorder_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = decode(args.recorder_dir, args.output)
    except (ValueError, OSError) as error:
        parser.exit(2, str(error) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
