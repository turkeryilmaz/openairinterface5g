#!/usr/bin/env python3
"""Flight-only recovery policy. Protocol restrictions outlive modem workers.

No policy input is inferred from text logs, ping, or interface existence.
The native datagram stream is independent of the recorder and its disk writer.
"""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Any, Optional

from radio_health import (GAUGE_METRICS, KNOWN_METRICS, MAX_RADIO_HEALTH_DATAGRAM,
                          parse_radio_health_datagram, radio_sample_progress_increased)

NANOSECOND = 1_000_000_000
MAX_DATAGRAM = MAX_RADIO_HEALTH_DATAGRAM
FIELDS = frozenset((
    "rx_samples", "tx_samples", "search_attempts", "sync_successes",
    "rrc_messages", "nas_messages", "rrc_state", "pdu_accepts", "pdu_active",
    "nas_reject", "rrc_hold_until_ns", "ue_slot_inputs", "ue_dl_completed", "ue_tx_completed",
    "drb_context_active",
))


class NativeChannel:
    """One private socketpair per worker, with bounded, validated input."""

    def __init__(self) -> None:
        self.reader, self.child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.reader.setblocking(False)
        self.sequence = -1
        self.invalid = 0
        self.gaps = 0
        self.latest: Optional[dict[str, Any]] = None
        self.radio_health: list[dict[str, Any]] = []
        self.radio_health_invalid = 0
        self.radio_health_received = 0

    def receive(self, pid: int, now_ns: Optional[int] = None) -> list[dict[str, Any]]:
        # Production validates against a clock sampled after recv. An explicit
        # clock is reserved for deterministic policy/channel fixtures.
        result = []
        for _ in range(32):
            value: Any = None
            try:
                raw = self.reader.recv(MAX_DATAGRAM + 1)
                receipt_ns = time.monotonic_ns() if now_ns is None else now_ns
            except BlockingIOError:
                break
            try:
                value = json.loads(raw)
                if isinstance(value, dict) and value.get("kind") == "radio_health":
                    snapshot = parse_radio_health_datagram(raw, pid, receipt_ns)
                    self.radio_health.append(snapshot)
                    self.radio_health_received += 1
                    continue
                if (len(raw) > MAX_DATAGRAM or not isinstance(value, dict)
                        or value.get("kind") != "native_progress"
                        or type(value.get("schema_version")) is not int or value["schema_version"] != 1
                        or type(value.get("pid")) is not int or value["pid"] != pid):
                    raise ValueError("invalid envelope")
                for key in ("sequence", "mono_ns", "send_drops"):
                    if type(value[key]) is not int or not 0 <= value[key] < 1 << 64:
                        raise ValueError("invalid counter")
                if (value["sequence"] <= self.sequence
                        or not 0 <= receipt_ns - value["mono_ns"] <= 5 * NANOSECOND):
                    raise ValueError("stale or unordered sample")
                fields = value["values"]
                if (not isinstance(fields, dict) or not fields.keys() <= FIELDS
                        or not all(type(v) is int and 0 <= v < 1 << 64 for v in fields.values())):
                    raise ValueError("invalid fields")
            except (ValueError, KeyError, TypeError):
                self.invalid += 1
                if isinstance(value, dict) and value.get("kind") == "radio_health":
                    self.radio_health_invalid += 1
                continue
            if self.sequence >= 0:
                self.gaps += value["sequence"] - self.sequence - 1
            self.sequence = value["sequence"]
            self.latest = value
            result.append(value)
        return result

    def take_radio_health(self) -> list[dict[str, Any]]:
        """Return parsed radio-health snapshots after one socket drain."""

        snapshots = self.radio_health
        self.radio_health = []
        return snapshots

    def close(self) -> None:
        for stream in (self.reader, self.child):
            try:
                stream.close()
            except OSError:
                pass


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    not_before_ns: int = 0
    watch_since_ns: Optional[int] = None
    retry_timer: Optional[str] = None


class RecoveryPolicy:
    """One session's retry restrictions and one worker's measured progress.

    nas_reject is one atomic word: generation[63:56], cause[55:48],
    policy/presence[47:40], T3502 timer octet[39:32], wait_seconds[31:0]. Policy 1 permits a
    cause-aware retry with preserved timer lower bounds; 2 blocks retry; 3 marks unsupported/malformed
    restrictions (also blocks). No packet contents or subscription IDs enter it.
    """

    def __init__(self, stall_seconds: float = 10.0, attempt_seconds: float = 120.0, role: str = "ue") -> None:
        if role not in ("ue", "gnb"):
            raise ValueError("role must be ue or gnb")
        self.role = role
        self.stall_ns = int(stall_seconds * NANOSECOND)
        self.attempt_ns = int(attempt_seconds * NANOSECOND)
        self.not_before_ns = 0
        self.blocked_reason: Optional[str] = None
        self.failures = 0
        self.registration_failures = 0
        self.t3502_raw = 0x42  # Session-learned timer survives worker replacement.
        self.last_reject_cause: Optional[int] = None
        self.generation = 0
        self._reset_attempt(0)

    def begin_attempt(self, now_ns: int) -> None:
        self.generation += 1
        self._reset_attempt(now_ns)

    def _reset_attempt(self, now_ns: int) -> None:
        self.started_ns = now_ns
        self.last_sample_ns: Optional[int] = None
        self.rx_changed_ns: Optional[int] = None
        self.cell_attempt_ns: Optional[int] = None
        self.attempt_expiry_check: Optional[tuple[int, int]] = None
        self.rx_samples: Optional[int] = None
        self.search_attempts = 0
        self.searching = False
        self.sync_successes = 0
        self.pdu_accepts = 0
        self.pdu_active = False
        self.context_available = False
        self.last_reject_word = 0
        self.values: dict[str, int] = {}
        self.stall_suspected_ns: Optional[int] = None
        self.rrc_hold_ns = 0
        self.retryable_reject = False
        self.slot_inputs = 0
        self.input_changed_ns: Optional[int] = None
        self.completions: dict[str, tuple[int, int]] = {}
        self.worker_suspected_ns: dict[str, int] = {}
        self.stable_progress_since_ns: Optional[int] = None
        self.radio_health_initialized = False
        self.radio_progress_observed = False
        self.radio_progress_observed_ns: Optional[int] = None
        self.radio_health_values: dict[int, dict[str, int]] = {}
        self.radio_health_source_ns: dict[int, int] = {}
        self.radio_previous: dict[int, dict[str, Any]] = {}
        self.radio_tx_faults: dict[int, dict[str, Any]] = {}
        self.gnb_progress_since: dict[int, int] = {}

    def _observe_tx_health(self, snapshot: dict[str, Any], now_ns: int) -> list[dict[str, Any]]:
        """Qualify sustained local TX faults, never infer delivery from send().

        The same ten-second persistence window used for worker stalls applies
        here. Every intervening interval must contain fresh, uninterrupted
        evidence. An isolated underflow, idle transmitter or missing telemetry
        is not grounds to restart either role.
        """
        device_id = snapshot["device_id"]
        previous = self.radio_previous.get(device_id)
        self.radio_previous[device_id] = snapshot
        reason = None
        evidence: dict[str, Any] = {}
        fresh = (previous is not None and previous["active"] and snapshot["active"]
                 and 0 < snapshot["mono_ns"] - previous["mono_ns"] <= 3 * NANOSECOND
                 and 0 <= now_ns - snapshot["mono_ns"] <= 3 * NANOSECOND
                 and snapshot["sequence"] == previous["sequence"] + 1
                 and snapshot["send_drops"] == previous["send_drops"]
                 and snapshot["backend"] == previous["backend"]
                 and snapshot["device_type"] == previous["device_type"]
                 and set(snapshot["supported"]) == set(previous["supported"])
                 and not any(snapshot["values"][name] < previous["values"][name]
                             for name in (KNOWN_METRICS - GAUGE_METRICS)
                             if name in snapshot["values"] and name in previous["values"]))
        if fresh:
            values, old = snapshot["values"], previous["values"]
            supported = set(snapshot["supported"])

            def delta(name: str) -> Optional[int]:
                if name not in supported or name not in values or name not in old or values[name] < old[name]:
                    return None
                return values[name] - old[name]

            requested = delta("tx_send_requested_samples")
            accepted = delta("tx_send_accepted_samples")
            rx = delta("rx_returned_samples")
            errors = delta("tx_async_time_error")
            polls = delta("tx_async_polls")
            enqueued = delta("tx_queue_enqueues")
            dequeued = delta("tx_queue_dequeues")
            # Each interval must show ongoing scheduled TX, asynchronous local
            # rejection and a live RX stream. Accepted bytes are not delivered
            # bytes: full send() returns do not clear this particular fault.
            if all(value is not None and value > 0 for value in (requested, accepted, rx, errors, polls)):
                reason = "persistent_local_tx_schedule_errors"
            else:
                inflight = ("tx_send_inflight" in supported
                            and values.get("tx_send_inflight") == old.get("tx_send_inflight") == 1)
                queued = ("tx_queue_depth" in supported
                          and values.get("tx_queue_depth", 0) > 0 and old.get("tx_queue_depth", 0) > 0
                          and enqueued is not None and dequeued == 0)
                # An idle UE in acquisition has neither a blocked send nor
                # pending queued samples. Do not mistake its silence for failure.
                if accepted == 0 and (inflight or queued):
                    reason = "persistent_local_tx_no_progress"
            evidence = {"requested_samples_delta": requested, "accepted_samples_delta": accepted,
                        "rx_samples_delta": rx, "time_error_delta": errors, "async_polls_delta": polls,
                        "queue_enqueues_delta": enqueued, "queue_dequeues_delta": dequeued}

        old_fault = self.radio_tx_faults.get(device_id)
        if self.role == "gnb" and self.failures:
            if not fresh or reason or not radio_sample_progress_increased(previous["values"], snapshot):
                self.gnb_progress_since.pop(device_id, None)
            else:
                since = self.gnb_progress_since.setdefault(device_id, previous["mono_ns"])
                if snapshot["mono_ns"] - since >= 60 * NANOSECOND:
                    self.failures = 0
                    return [{"event": "stable_radio_progress", "device_id": device_id, "process_backoff_reset": True}]
        if reason is None:
            self.radio_tx_faults.pop(device_id, None)
            if old_fault is not None:
                return [{"event": "radio_tx_fault_observation_cleared", "device_id": device_id,
                         "reason": "condition_absent" if fresh else "evidence_not_contiguous_or_fresh",
                         "previous_reason": old_fault["reason"], "qualified": False}]
            return []
        since = (old_fault["since_source_ns"] if old_fault is not None and old_fault["reason"] == reason
                 else previous["mono_ns"])
        duration = snapshot["mono_ns"] - since
        qualified = duration >= self.stall_ns
        self.radio_tx_faults[device_id] = {
            "reason": reason, "since_source_ns": since, "last_source_ns": snapshot["mono_ns"],
            "receipt_ns": now_ns, "observed_duration_ns": duration, "qualified": qualified,
            "persistence_required_ns": self.stall_ns, "evidence": evidence,
        }
        if old_fault is None or old_fault["reason"] != reason or qualified != old_fault["qualified"]:
            return [{"event": "radio_tx_fault_observation", "device_id": device_id,
                     **self.radio_tx_faults[device_id], "candidate_action": "restart" if qualified else "observe",
                     "delivery_state": "not_established_by_send_acceptance"}]
        return []

    def observe_radio_health(self, snapshot: dict[str, Any], now_ns: int) -> list[dict[str, Any]]:
        """Record radio progress and qualified local TX failure for either role."""

        changes = self._observe_tx_health(snapshot, now_ns)
        device_id = snapshot["device_id"]
        if not snapshot["active"]:
            self.radio_health_values.pop(device_id, None)
            self.radio_health_source_ns.pop(device_id, None)
            return changes
        self.radio_health_initialized = True
        previous_values = self.radio_health_values.get(device_id)
        previous_source_ns = self.radio_health_source_ns.get(device_id)
        fresh_pair = previous_source_ns is not None and 0 < snapshot["mono_ns"] - previous_source_ns <= 3 * NANOSECOND
        self.radio_health_values[device_id] = dict(snapshot["values"])
        self.radio_health_source_ns[device_id] = snapshot["mono_ns"]
        if fresh_pair and radio_sample_progress_increased(previous_values, snapshot):
            was_observed = self.radio_progress_observed
            self.radio_progress_observed = True
            self.radio_progress_observed_ns = now_ns
            if not was_observed:
                changes.append({
                    "event": "positive_radio_progress_observed",
                    "candidate_action": "observe",
                    "qualified": False,
                })
        return changes

    def observe(self, sample: dict[str, Any], now_ns: int) -> list[dict[str, Any]]:
        if self.role == "gnb":
            # gNB has no UE NAS, DRB, attach or tunnel deadline. Only positive
            # radio health permits a later unexpected-crash retry.
            self.last_sample_ns = sample["mono_ns"]
            self.values = sample["values"]
            return []
        changes = []
        v = sample["values"]
        previous_values = self.values
        previous_sample_ns = self.last_sample_ns
        self.last_sample_ns = sample["mono_ns"]
        self.values = v
        rx = v.get("rx_samples")
        if rx is not None and rx != self.rx_samples:
            self.rx_samples = rx
            self.rx_changed_ns = now_ns
            self.stall_suspected_ns = None
        inputs = v.get("ue_slot_inputs", self.slot_inputs)
        if inputs > self.slot_inputs:
            self.input_changed_ns = now_ns
        self.slot_inputs = inputs
        for field in ("ue_dl_completed", "ue_tx_completed"):
            if field in v:
                previous = self.completions.get(field)
                if previous is None or previous[0] != v[field]:
                    self.completions[field] = (v[field], now_ns)
                    self.worker_suspected_ns.pop(field, None)
        searches = v.get("search_attempts", self.search_attempts)
        new_search = searches > self.search_attempts
        self.search_attempts = searches
        sync = v.get("sync_successes", self.sync_successes)
        if new_search:
            self.searching = True
            self.cell_attempt_ns = None
            self.attempt_expiry_check = None
        if sync > self.sync_successes and self.cell_attempt_ns is None:
            self.searching = False
            self.cell_attempt_ns = now_ns
            changes.append({"event": "cell_acquired", "count": sync})
        self.sync_successes = sync
        accepts = v.get("pdu_accepts", self.pdu_accepts)
        if accepts > self.pdu_accepts:
            changes.append({"event": "pdu_accepted", "count": accepts})
            self.registration_failures = 0
            self.last_reject_cause = None
        self.pdu_accepts = accepts
        previous_context = self.context_available
        self.pdu_active = bool(v.get("pdu_active", 0))
        # Reestablishment/service recovery can resume an accepted session without
        # another PDU Session Establishment Accept. Require an actual configured
        # or resumed DRB plus this worker's earlier NAS acceptance. RRC_CONNECTED
        # and PHY progress alone do not establish a user-plane context.
        self.context_available = self.pdu_active or (
            self.pdu_accepts > 0 and bool(v.get("drb_context_active", 0)))
        if not previous_context and self.context_available and not self.pdu_active:
            changes.append({"event": "drb_context_restored", "application_delivery_verified": False})
        if previous_context and not self.context_available:
            if not self.searching:
                self.cell_attempt_ns = now_ns
            changes.append({"event": "pdu_path_lost"})
        if self.context_available:
            self.searching = False
            self.cell_attempt_ns = None
            self.attempt_expiry_check = None
        self.rrc_hold_ns = v.get("rrc_hold_until_ns", 0)
        packed = v.get("nas_reject", 0)
        if packed and packed != self.last_reject_word:
            self.last_reject_word = packed
            cause = (packed >> 48) & 255
            policy_byte = (packed >> 40) & 255
            policy = policy_byte & 0x7f
            t3502_present = bool(policy_byte & 0x80)
            if t3502_present:
                self.t3502_raw = (packed >> 32) & 255
            wait = packed & 0xFFFFFFFF
            self.last_reject_cause = cause
            if policy == 1:
                self.retryable_reject = True
                self.registration_failures += 1
                # TS 24.501 5.5.1.2.7: selected protocol errors exhaust
                # the short retry counter; the fifth failure starts T3502.
                if cause in (95, 96, 97, 99, 111):
                    self.registration_failures = 5
                if self.registration_failures >= 5:
                    encoded = self.t3502_raw
                    unit, value = encoded >> 5, encoded & 31
                    factor = 2 if unit == 0 else 360 if unit == 2 else 60
                    if unit == 7:
                        self.blocked_reason = "unsupported_deactivated_t3502"
                    wait = max(wait, value * factor)
                    self.registration_failures = 0
                self.not_before_ns = max(self.not_before_ns, now_ns + wait * NANOSECOND)
            else:
                self.blocked_reason = f"nas_reject_{cause}_policy_{policy}"
            changes.append({"event": "nas_reject", "cause": cause, "policy": policy,
                            "wait_seconds": wait, "not_before_ns": self.not_before_ns,
                            "registration_failures": self.registration_failures,
                            "t3502_present": t3502_present, "session_t3502_raw": self.t3502_raw})
        # Reset process-crash escalation only after a minute of continuously
        # observed protocol/PHY progress. This does not prove application
        # delivery and never clears a network restriction or NAS retry counter.
        progress_fields = ("rx_samples", "ue_slot_inputs", "ue_dl_completed", "ue_tx_completed")
        progressing = (previous_context and self.context_available and previous_sample_ns is not None
                       and 0 < sample["mono_ns"] - previous_sample_ns <= 3 * NANOSECOND
                       and all(field in previous_values and v.get(field, 0) > previous_values[field]
                               for field in progress_fields))
        if not progressing:
            self.stable_progress_since_ns = None
        elif self.stable_progress_since_ns is None:
            self.stable_progress_since_ns = now_ns
        elif self.failures and now_ns - self.stable_progress_since_ns >= 60 * NANOSECOND:
            previous_failures = self.failures
            self.failures = 0
            changes.append({"event": "stable_protocol_progress", "process_backoff_reset": True,
                            "previous_process_failures": previous_failures,
                            "observed_duration_ns": now_ns - self.stable_progress_since_ns})
        return changes

    def tick(self, now_ns: int) -> Decision:
        if self.blocked_reason:
            return Decision("observe", self.blocked_reason)
        for fault in self.radio_tx_faults.values():
            if fault["qualified"] and 0 <= now_ns - fault["last_source_ns"] <= 3 * NANOSECOND:
                return Decision("restart", fault["reason"], watch_since_ns=fault["since_source_ns"])
        if self.role == "gnb":
            if self.radio_progress_observed:
                return Decision("observe", "gnb_radio_progress_observed")
            if self.radio_health_initialized:
                return Decision("observe", "gnb_radio_initialized_without_positive_progress")
            return Decision("observe", "gnb_radio_health_unavailable")
        if self.last_sample_ns is None or now_ns - self.last_sample_ns > 3 * NANOSECOND:
            # Telemetry absence is not proof that radio processing has stopped.
            self.attempt_expiry_check = None
            return Decision("observe", "native_telemetry_unavailable")
        if self.rx_changed_ns is not None and now_ns - self.rx_changed_ns >= self.stall_ns:
            if self.stall_suspected_ns is None:
                self.stall_suspected_ns = now_ns
            elif now_ns - self.stall_suspected_ns >= NANOSECOND:
                return Decision("restart", "radio_rx_progress_stalled", watch_since_ns=self.rx_changed_ns)
        if self.input_changed_ns is not None and now_ns - self.input_changed_ns <= 3 * NANOSECOND:
            for field, (_, changed_ns) in self.completions.items():
                if now_ns - changed_ns >= self.stall_ns:
                    suspected = self.worker_suspected_ns.setdefault(field, now_ns)
                    if now_ns - suspected >= NANOSECOND:
                        return Decision("restart", field + "_progress_stalled", watch_since_ns=changed_ns)
        else:
            self.worker_suspected_ns.clear()
        if now_ns < max(self.not_before_ns, self.rrc_hold_ns):
            self.attempt_expiry_check = None
            return Decision("observe", "protocol_backoff", max(self.not_before_ns, self.rrc_hold_ns))
        if (not self.context_available and self.cell_attempt_ns is not None
                and now_ns - self.cell_attempt_ns >= self.attempt_ns):
            # Give the worker one observation interval to report a concurrent
            # restoration before signalling shutdown. Repeated ticks over the
            # same sample cannot confirm failure; missing telemetry is not one.
            if self.attempt_expiry_check is None:
                self.attempt_expiry_check = (now_ns, self.last_sample_ns)
            first_check, source_sample = self.attempt_expiry_check
            if self.last_sample_ns >= first_check + NANOSECOND and self.last_sample_ns > source_sample:
                return Decision("restart", "cell_present_attempt_expired", watch_since_ns=self.cell_attempt_ns)
            return Decision("observe", "confirm_cell_present_attempt_expired", first_check + NANOSECOND)
        self.attempt_expiry_check = None
        if self.pdu_active:
            return Decision("observe", "pdu_established_path_unverified")
        return Decision("observe", "drb_context_restored_path_unverified" if self.context_available else "acquiring")

    def exited(self, now_ns: int, returncode: int, operator_stop: bool, controlled_recovery: bool = False) -> Decision:
        if operator_stop:
            return Decision("stop", "operator_stop")
        if self.role == "gnb":
            if returncode == 0 and not controlled_recovery:
                return Decision("stop", "unclassified_zero_exit")
            if not self.radio_progress_observed:
                return Decision("stop", "startup_failed_without_positive_radio_progress")
            self.failures += 1
            delay = (5, 15, 30, 60)[min(self.failures - 1, 3)]
            reason = ("controlled_radio_recovery" if controlled_recovery
                      else f"unexpected_nonzero_exit_{returncode}_after_positive_radio_progress")
            return Decision("retry", reason, now_ns + delay * NANOSECOND, retry_timer="process")
        if self.blocked_reason:
            return Decision("stop", self.blocked_reason)
        if self.last_sample_ns is None:
            return Decision("stop", "startup_failed_without_native_telemetry")
        if returncode == 0 and not (self.retryable_reject or controlled_recovery):
            return Decision("stop", "unclassified_zero_exit")
        self.failures += 1
        delay = (5, 15, 30, 60)[min(self.failures - 1, 3)]
        process_deadline = now_ns + delay * NANOSECOND
        deadline = max(self.not_before_ns, self.rrc_hold_ns, process_deadline)
        timer = "process" if deadline == process_deadline else "NAS" if deadline == self.not_before_ns else "RRC"
        reason = "controlled_recovery" if controlled_recovery else f"unrequested_exit_{returncode}"
        return Decision("retry", reason, deadline, retry_timer=timer)

    def snapshot(self) -> dict[str, Any]:
        return {"role": self.role, "generation": self.generation, "failures": self.failures,
                "registration_failures": self.registration_failures, "t3502_raw": self.t3502_raw,
                "not_before_ns": self.not_before_ns, "blocked_reason": self.blocked_reason,
                "last_reject_cause": self.last_reject_cause, "native_values": self.values,
                "attempt_expiry_check": self.attempt_expiry_check,
                "radio_health_initialized": self.radio_health_initialized,
                "radio_progress_observed": self.radio_progress_observed,
                "radio_progress_observed_ns": self.radio_progress_observed_ns,
                "radio_tx_faults": self.radio_tx_faults}
