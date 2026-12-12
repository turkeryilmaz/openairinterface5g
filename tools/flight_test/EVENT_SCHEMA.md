# Numeric flight events, schema version 1

Capture is off unless OAI_FLIGHT_RECORDER_DIR names an existing directory at log initialization. capture.py enables it in a new private run directory. Radio algorithms are unchanged. Numeric capture is implemented for x86_64 and aarch64 with always-lock-free producer atomics. Other OAI-supported architectures compile an inert API and report capture unavailable when requested; use a 64-bit OS/build on the CM5 and verify recorder files before takeoff.

Every event has event, a–f, ring, sequence, mono_ns and realtime_ns. Sequence numbers are global across all producer rings; gaps within one ring are expected when other rings emit. Time fields are integer nanoseconds; realtime is Unix UTC epoch. Monotonic values compare only within one boot. INT64_MIN means unavailable. Ordinary stdout timestamps are receipt times; numeric timestamps are captured at the source event. File/sequence order across threads can differ from timestamp order.

## Timestamped Scheduler Measurements

Events 129 and 130 share the existing per-cell 640 ms scheduler snapshot cadence,
under the existing scheduler lock, bounded to 16 UEs. The identity packs RNTI in
bits 0–15, PHY ID in 16–31 and module ID in 32–47. The decoder retains the
column name `cell_id` for compatibility. The PHY ID comes from the slot
indication and need not equal the physical cell identity (PCI). Event 130 precedes the same
UE's counter records. Its generation is assigned once per UE object and is not
reused during that MAC instance's lifetime. Combine it with the capture/attempt,
module and cell; never treat it as a cross-host or permanent subscriber identity.
New contexts, counter decreases and observation gaps break derived rate lines.
Older captures have no generation and cannot prove same-RNTI continuity.

Event 129 records the scheduler's existing smoothed BLER estimate, not a new
independent measurement. The scheduler updates after at least ten radio frames
(100 ms): 0.9 times the previous estimate plus 0.1 times first-retransmission
count divided by initial-transmission count in that window. It retains the
estimate when there are no initial transmissions. A snapshot may therefore
repeat an older value; the last scheduled counts describe the last update,
not the 640 ms plotting interval. The initialization default is unavailable
until a statistics update includes a transmission. Invalid/non-finite estimates
are also unavailable. Multiply the decoded fraction by 100 for percent.

Events 131/132 supplement 25/26 with rounds 4–7 only when the configured maximum
exceeds four attempts. Round zero is the initial transmission; the maximum
counts attempts, not retransmissions. These remain cumulative counters.

Event 90 (`UE_TX_CHANNEL_CONTEXT`) is emitted at PRACH waveform preparation in
the current implementation. A point identifies a preamble, synchronization
generation and scheduled frame/slot. It is neither a periodic connectivity
sample nor proof of successful RF transmission. Compare it with nearby UE_RA,
UE_SYNC and PRACH span records to understand retries; report display sampling
can omit intermediate points even when the raw records exist.

## Detail selection and recorder health

`balanced` detail selects each thread/group's first eight opportunities and then
uses a deterministic 64-bit key mixer to select approximately 1/64 of ordinary
observations. This is a diagnostic volume policy, not a radio-health threshold.
`full` bypasses this selection; older periodic emitters keep their own documented
cadence. Explicit forced observations bypass reduction, including the transport,
deadline and decoder failures described below. Repeated RLC failure callbacks
are an exception: event119 retains the first eight per thread, then samples
repetitions to bound a notification storm. In the steady
cohort, equal keys select identically across groups, but per-thread warmup and
forced observations can differ. Pair records only through their actual keys and
existing unambiguous sequence rules, never by assuming all stages are present.

Stable group IDs are 1 TX mapper (all result/energy/quality sidecars together),
2 backend submit, 3 send, 4 result, 5 queue, 6 reorder, 7 UE timestamp origin,
8 UE schedule plus anchor, 9 deadline, 10 UE PDSCH, 11 gNB PDSCH grant and
12 RLC failure, 13 UE generated-power request, 14 UE MAC power-control context,
and 15 UE relative translation plus bounds. The transport keys are their respective radio sample timestamps;
the mapper key combines frame, slot and channel. They are deterministic cohorts,
not independent random samples and not estimates of rare-failure probability.

Power groups13..15 use changing per-producer, per-channel opportunity counters,
not a hash of a constant power tuple. Fixed state remembers the last instance
and transition signature: selected power/generator reference for13;
pathloss/closed-loop adjustment/TPC delta/p-Max for14; correction/minimum/maximum/
selected power for15. A change forces selection. PRACH requests and unknown
inputs remain selected. Steady clipping is sampled even when raw request differs
from the selected bound. Group15 admits115 and62 together; ring overflow can
still lose one member and is reported separately. Intermediate omitted raw
requests and per-slot control rows are unavailable, not inferred unchanged.

The recorder writes a health record and clock reference every second.
It writes per-ring and sampling counters when they change and once more
at orderly shutdown. These counters are cumulative.

- `sampling_config`: `detail_mode`, `selection_period`, `warmup_opportunities`,
  `groups` and `key_mix_version`. Written once in the first file.
- `sampling_health`: cumulative `evaluated`, `retained` and `reduced` observation
  opportunities per `ring` and `group`, with `snapshot_mono_ns`, `detail_mode` and
  `selection_period`. Evaluated equals retained plus reduced. A retained decision
  can emit multiple sidecars, can lose an event to ring pressure, or can be followed
  by shutdown; these are not counts of successfully written events.
- `ring_health`: capacity, occupancy high-water mark and cumulative
  `dropped_ring_full`, `dropped_reserved`, `dropped_capacity` per ring.
- `event_loss`: cumulative reservation/capacity rejects per ring and event ID.
  `event_known=0` with event `4294967295` combines IDs outside the fixed 0..255
  accounting bins. Such unknown events keep critical admission priority.
- `writer_health`: cumulative records drained, physical lines/bytes written,
  attempted write calls, bytes accepted including buffered bytes, current buffered
  bytes, drain passes/wall time/clock errors, and configured batch/quantum/reserve.
  These values describe the snapshot before its own record is written.

Snapshots are cumulative; use the latest observation for each key, not their sum.
They are live observations, not an atomic cross-ring snapshot. A failed snapshot
clock is `INT64_MIN`. The process footer remains the aggregate loss authority.
`dropped_ring_full` includes both rejects at the reserved boundary and at physical
capacity. Intentional `reduced` opportunities are separate from actual losses.
The 128-entry critical reserve does not prevent critical losses if a ring fills.
`decode_events.py` retains the latest metadata under `recorder_observations` in
its summary, without adding per-event loss counts again to the process footer.

| ID/name | a | b | c | d | e | f |
|---|---|---|---|---|---|---|
|129 GNB_UE_BLER|RNTI/PHY/module identity|UE context generation|DL BLER in millionths|UL BLER in millionths|DL scheduled count at last update|UL scheduled count at last update|
|130 GNB_UE_CONTEXT|RNTI/PHY/module identity|UE context generation|frame|DL maximum HARQ attempts|UL maximum HARQ attempts|reserved|
|131 GNB_DL_HARQ_HIGH|RNTI|round 4|round 5|round 6|round 7|maximum attempts|
|132 GNB_UL_HARQ_HIGH|RNTI|round 4|round 5|round 6|round 7|maximum attempts|
|10 UE_SYNC|UE instance|1 success / 0 failure|HW slot offset on success|CFO Hz on success|RX sample offset on success|reserved|
|11 UE_AGC|UE instance|requested delta dB|adjusted requested delta dB|configured gain minus offset dB|backend result|reserved|
|12 UE_MEASUREMENTS|UE instance|SFN*1000+slot|physical cell ID|SSB index|L1 RSRP dBm|L1 SINR dB|
|13 UE_RA|UE instance|SFN*1000+slot or -1|C-RNTI/temporary RNTI|1 success,2 contention fail,3 RAR fail|RA type on success/state on failure|CFRA on success|
|14 UE_RRC|UE instance|connected state enum|reserved|reserved|reserved|reserved|
|15 UE_PDU|UE instance|PDU session ID|PDU type enum|1 decoded/config-matched accept|reserved|reserved|
|16 UE_TA|UE instance|SFN*1000+slot|C-RNTI|TA command|TA type enum|reserved|
|17 UE_NAS|UE instance|0 RX,1 TX,2 ITTI dispatch,3 Registration Request construction,4 reject decision|message type or -1; ITTI ID for dispatch; cause for rejection|security result for RX, outer header for TX, 5GMM mode for dispatch, security-container flag for construction, policy for reject|length or 0; registration type for construction; wait seconds for reject|5GMM state|
|18 UE_RRC_TIMER|UE instance|timer number|1 start,2 stop,3 expire|duration ms|RRC state|reserved|
|19 UE_CONTROL|UE instance|1 RRC transition,2 RLF,3 idle fallback,4 NAS reject|old state or reject cause|new state or reject policy|release cause or raw T3346 (-1 absent)|reserved or raw T3502 (-1 absent)|
|20 GNB_SLOT|gNB module|PHY ID|SFN|slot|reserved|reserved|
|21 GNB_UE_BYTES|PHY ID|RNTI|SFN|DL MAC SDU bytes|UL MAC SDU bytes|link failure flag (UL failure on older builds)|
|22 GNB_UE_RADIO|RNTI|DL MCS|UL MCS|DL HARQ errors|UL HARQ errors|UL DTX|
|23 GNB_RA|0 initiation,1 positive feedback,2 negative feedback,3 Msg3 exhausted|RNTI|SFN*1000+slot (slot placeholder 0 for stage 3)|RA-RNTI|RAPID or Msg3 round for stage 3|TA for stage 0, maxHARQ for stage 3|
|24 GNB_UE_LINK|RNTI|scheduler normalized PH dB|scheduler PCMAX dBm|PUCCH DTX|mean RSRP or unavailable|mean SINR*10 or unavailable|
|25 GNB_DL_HARQ|RNTI|round0 count|round1 count|round2 count|round3 count|DL MAC transport bytes|
|26 GNB_UL_HARQ|RNTI|round0 count|round1 count|round2 count|round3 count|UL MAC transport bytes|
|27 UE_NAS_COUNT|UE instance|0 before RX security,1 after RX security,2 TX handoff,3 Registration Request construction|current UL NAS COUNT|current DL NAS COUNT|context presence mask: 1 integrity,2 ciphering|5GMM state|
|30 RADIO_RX|device-type enum|UHD sample ticks|requested samples|returned samples|RX error enum|has_time_spec|
|31 RADIO_TX|device-type enum|scheduled sample ticks|requested samples|returned samples|burst flags (direct path)|0 direct / 1 TX worker|
|40 RADIO_GAIN|radio binding (currently 0)|result generation|requested gain mdB, or INT64_MIN unavailable|RX device readback mdB, when valid|TX device readback mdB, when valid|status bits 0..7; operation bits 8..15; valid flags from bit 16|
|41 RADIO_GAIN_TIME|radio binding (currently 0)|result generation|request ID, including 0 at startup|begin device ticks, or INT64_MIN unavailable|end device ticks, or INT64_MIN unavailable|valid flags: bit 0 RX readback, bit 1 TX readback, bit 2 device bracket|
|42 RADIO_RX_LEVEL|radio binding (currently 0)|signed gain generation: positive valid sample context, negative invalid context|first received sample tick|mean complex power mdBFS, or INT64_MIN unavailable|peak component mdBFS, or INT64_MIN unavailable|near-rail component count in upper 32 bits; sampled component count in lower 32 bits|
|43 UE_TX_POWER_REQUEST|UE instance|SFN*1000+slot|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS|current channel PDU request dBm|actual digital generator amplitude/reference|channel-specific packed resource|
|44 GNB_TX_REFERENCE|SFN*1000+slot|configured ssPBCH power dBm|actual TX_AMP at SSB generation|SSB index|SSB start symbol|antenna port bits 0..15; beam index 16..31; SSB start subcarrier 32..63|
|45 RADIO_RX_DECISION|source: 1 UE_SSB,2 GNB_PUSCH,3 UE_SEARCH,4 HEADROOM|sample-context gain generation|exact context end sample tick|mean level mdBFS, or INT64_MIN unavailable|candidate RX gain mdB, or INT64_MIN unavailable|reason bits 0..7; would-change bit 8; submitted bit 9; activity-valid bit 10; search-failed bit 11; phase-present bit 12; tracking bit 13 (otherwise acquisition when present); preserve unknown bits|
|46 RADIO_RX_DECISION_INPUT|same source|same generation|same exact context end sample tick|reported RX gain mdB, or INT64_MIN unavailable|peak component mdBFS, or INT64_MIN unavailable|error mdB only for TRACK_LEVEL/DEADBAND, otherwise INT64_MIN|
|49 RADIO_TX_POWER|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS|SFN*1000+slot|status bits 0..7 and applied bit 8|requested power mdBm|internal estimated output mdBm only for status 0, otherwise INT64_MIN|amplitude coefficient Q30 only for status 0, otherwise INT64_MIN|
|50 RADIO_TX_POWER_SAMPLES|same channel|same SFN*1000+slot|complex sample count|input sum(I²+Q²) raw integer codes|output sum(I²+Q²) only for status 0, otherwise INT64_MIN|input peak component upper 32 bits; output peak component lower 32 bits|
|51 RADIO_TX_REJECT|radio binding (currently 0)|SFN*1000+slot|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS or 0 generic|reason: 1 layout,2 span,3 overlap,4 power limit,5 profile|actuation requested bool|reserved 0|
|52 RADIO_TX_POWER_QUALITY|same channel|same SFN*1000+slot|quantization power error mdB only for status 0, otherwise INT64_MIN|quantization EVM parts per billion only for status 0, otherwise INT64_MIN|profile uncertainty mdB, or INT64_MIN unavailable|component full-scale integer code|
|58 RADIO_TX_RELATIVE_POWER|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS or 0 generic|SFN*1000+slot|status bits 0..7 and applied bit 8|selected nominal mdB|requested digital dBFS mdB only for status 0, otherwise INT64_MIN|realized digital dBFS mdB only for status 0, otherwise INT64_MIN|
|59 RADIO_TX_RELATIVE_QUALITY|same channel|same SFN*1000+slot|complex sample count|quantization power error mdB only for status 0, otherwise INT64_MIN|quantization EVM parts per billion only for status 0, otherwise INT64_MIN|amplitude coefficient Q30 only for status 0, otherwise INT64_MIN|
|60 RADIO_TX_RELATIVE_CONFIG|role: 0 UE,1 gNB|component full-scale integer code|digital reference mdBFS|minimum nominal|maximum nominal|fixed analog TX gain mdB, or INT64_MIN unavailable|
|61 RADIO_TX_RELATIVE_ERASURE|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS or 0 generic|SFN*1000+slot|relative mapping status that caused the erasure|zeroed complex sample count|reserved 0|reserved 0|
|62 UE_TX_RELATIVE_BOUNDS|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS|SFN*1000+slot or -1|effective minimum nominal|effective maximum nominal|MAC requested nominal|MAC selected nominal|
|63 RADIO_TX_RELATIVE_SAMPLES|channel: 1 PRACH,2 PUSCH,3 PUCCH,4 SRS or 0 generic|SFN*1000+slot|complex sample count|input sum(I²+Q²) raw integer codes|output sum(I²+Q²) only for status 0, otherwise INT64_MIN|input peak component upper 32 bits; output peak component lower 32 bits|
|65 GNB_PRACH_DECISION|SFN*1000+slot|packed gNB/occasion/frequency/start-symbol|candidate energy 0.1 dB|I0 before update 0.1 dB|configured margin 0.1 dB|RAPID bits 0..15, decision flags 16..19, actual noise count 32..63|
|66 GNB_PRACH_TIMING|same SFN*1000+slot|same occasion metadata|raw correlation-bin delay|normalized TA|actual noise count before update|RAPID bits 0..15, decision flags 16..19, required noise count 32..63|
|67 GNB_PRACH_CONFIG|same SFN*1000+slot|same occasion metadata|format bits 0..7, occasion count 8..15, restricted set 16..47|sequence-length code: 0 long, 1 short|NCS|PRACH SCS code bits 0..31, UL numerology 32..63|

`RADIO_GAIN` status values are 0 OK, 1 BUSY, 2 UNSUPPORTED, 3 INVALID,
4 STALE, 5 CLOSED, 6 BACKEND_ERROR and 7 TX_PENDING. Operation values are
0 SET_RX, 1 SET_TX and 2 RETUNE. The valid-flag bits are carried unchanged in
both result records; a decoder must retain unknown bits rather than treating
them as a known validity state. A requested-gain field is valid only for a
SET_RX or SET_TX request with nonzero request ID. The initial startup record has
request ID 0 and its requested-gain field is INT64_MIN, meaning unavailable.

The RX/TX readbacks are device-reported gain settings, not RF-power
calibration. `RADIO_GAIN_TIME` begin/end values bracket device interaction only;
they do not establish gain settling, an on-air boundary, or an RF timestamp.
The radio-gain decoder writes generic `events.csv` as before, plus typed
`radio_gain.csv` result rows and `radio_rx_level.csv` sampler rows. It joins one
result and one time record only when their `(radio, generation)` key is unique;
missing or ambiguous metadata remains unavailable. It does not invent a source
timestamp from the bracket values. The decoder helper uses `None` for unavailable
values; the corresponding CSV cells are blank, never synthetic zeroes.

`RADIO_RX_LEVEL` is emitted only on every 32nd successful one-antenna read with
a valid buffer. It samples at most 64 evenly spaced complex samples (therefore
at most 128 components), and its near-rail count applies only to those sampled
components. It is not a claim about clipping across the entire read buffer. A
negative signed generation means the sample context was invalid; its absolute
value remains the associated gain generation. A zero generation is also an
invalid context.

RADIO_RX_DECISION records selected RX policy evaluations: a changed proposal,
a reason transition, or the periodic one-second record. Source values are 1
UE_SSB, 2 GNB_PUSCH, 3 UE_SEARCH, and 4 HEADROOM. Reasons are 0 HOLD_INVALID,
1 HOLD_UNSUPPORTED, 2 HOLD_STALE, 3 HOLD_TRANSITION, 4 HOLD_INACTIVE,
5 HOLD_DEADBAND, 6 HOLD_COOLDOWN, 7 HOLD_LIMIT, 8 REDUCE_OVERLOAD,
9 TRACK_LEVEL, and 10 SEARCH_STEP. Its packed flags retain the raw numeric word
and every unknown bit in radio_rx_decisions.csv; known bits describe a proposal
(would_change), successful policy submission (submitted), input activity,
and failed search. They do not prove a completed driver transaction, RF gain
change, settled gain, or calibrated connector level.

If phase-present is absent, the phase is unavailable (including older captures);
it must not be inferred as acquisition from a zero tracking bit.

RADIO_RX_DECISION_INPUT is the co-emitted input detail for the same source,
gain generation, and exact context-end sample tick. It carries the reported
device RX gain and sampled peak independently of whether its decision result is
valid. Its error is meaningful only when the paired decision reason is
TRACK_LEVEL or HOLD_DEADBAND; other reasons retain the raw sentinel and have a
blank typed error. The decoder writes one decision row to
radio_rx_decisions.csv and joins input fields only when records share one
recorder ring, source, generation, and end tick and form a strictly monotonic
decision/input sequence. Missing inputs are marked missing; unequal record
counts, non-monotonic sequence numbers, or any nonalternating decision/input
order are marked ambiguous. In either case, all input-derived columns remain
blank. It never constructs an input
from a similarly keyed record in another thread/ring.

The serving reference uses a raw unitary-FFT per-bin mean divided by converter
full-scale squared. It is a full-grid-equivalent level: do not divide it by N
and do not apply an occupancy normalization. Inactive and search paths use their
corresponding raw-read mean. HEADROOM evaluates 64 samples per read, independently
of the ID 42 sampler, which still emits one record in 32 successful reads with
its existing meaning unchanged. These fields are engineering references only:
they do not measure on-air RF power or establish an ADC protection guarantee.

The initial RX policy constants are target -18 dBFS, 3 dB deadband, 3 dB maximum
and search steps, 200 ms cooldown, and 0.25 filter weight. They remain
engineering settings pending RF characterization; the current flight
configuration observes decisions and does not actuate them. The
agc-rx-settle-us default of 20000 microseconds is a configurable engineering
quarantine after a device transaction. It is not a sample-exact analog-settling
measurement or a calibration.

UE_TX_POWER_REQUEST is emitted once after each PRACH, PUSCH, PUCCH, or SRS
generator completes. Its dBm value is the current channel PDU request, and its
generator value is the exact digital amplitude/reference used by that generator:
PRACH, PUCCH, and SRS carry the AMP/tx_amp argument; PUSCH carries 32767, the
fixed Q15 nr_modulation() constellation reference. Neither is a waveform power
measurement, RF gain, calibrated RF output, or a power-control actuation.
For ID 43, f packs PRACH as freq_msg1 bits 32..47, start symbol 24..31, num_ra
16..23, format 8..15, and preamble 0..7. PUSCH packs RB start 0..15, RB size
16..31, start symbol 32..39, number of symbols 40..47, modulation order 48..55,
and layers 56..63. PUCCH uses the same first four fields for PRB start, PRB size,
start symbol, and number of symbols; format is 48..55 and the active PDU index
is 56..63. SRS packs BWP start 0..15, BWP size 16..31, time start 32..39, actual
number of SRS symbols 40..47, frequency position 48..55, and actual antenna-port
count 56..63. The typed decoder labels these common columns resource_first,
resource_count, start_symbol, symbol_count, detail_0, and detail_1; their
channel-specific meanings are the packing just defined.

GNB_TX_REFERENCE is emitted after SSB generation. It carries the configured
ss_pbch_power and the generator's current TX_AMP, together with SSB placement.
It does not report calibrated, settled, measured, or on-air RF power. A record
uses no payload or IQ data. Zero is a real numeric field value; only INT64_MIN
means unavailable. The decoder writes generic events.csv plus typed
ue_tx_power.csv and gnb_tx_reference.csv files.

Counters are cumulative unless stated otherwise. Start new rate segments after process restart, counter reset or RNTI reuse. SFN wraps every 10.24 s. UE_AGC reports existing configured/backend values, not calibrated hardware readback. A PDU accept is not proof of working traffic. MAC bytes are not useful video payload. RRC/RA events are selected milestones, not a complete state-machine trace. ID 1 is reserved for lifecycle.

GNB snapshots run under the existing scheduler lock every 64 frames (640 ms), for at most 16 UEs/cell, with four HARQ rounds. This campaign uses one UE; larger deployments need expanded coverage. Link measurement accumulators may be empty/reset: unavailable is explicit. Scheduler PH is normalized using PRB/MCS factors; it is not the raw received PHR. PH/PCMAX can still hold initialization defaults before a PHR is received (the scheduler treats PCMAX zero as unavailable). Do not interpret these default zeros as measured headroom or power. UE serving SSB measurements follow existing L1 reporting. Successful USRP calls are sampled once per 1,024 calls using call counters independent of sample-block sizes; anomalous returns and RX errors are captured. Device type is not a serial number; multi-radio runs need an additional device identifier.

The private radio-health channel drains UHD TX asynchronous metadata and retains typed counters and last-event identity in `radio_health.*.log`. Numeric RADIO_TX events separately describe sample acceptance, which does not prove RF delivery. Stderr L/U/O characters are not authoritative late-packet counts or restart triggers. Additional ordinary OAI logs are retained subject to privacy/volume limits.

The normal-priority writer drains 64 lifetime thread rings of 1,024 records to sequential files of at most 16 MiB. Files are never overwritten. Total-byte caps are optional (zero by default), with a configurable 512 MiB free-space reserve. Overflow/no-slot/loss is explicit. Use a separate capture directory for each process. The eight internal file-descriptor slots do not limit retained file count. No subscriber keys, packet payloads or IQ arrays enter numeric records.

Clock correlations bound clock-read skew, not UTC accuracy. A missing clean footer can mean crash, kill, capture failure or still-running process. Power loss can lose buffered events. Producer hooks add clocks/atomics/fixed copies, with no added allocation, locks, printf or file I/O. Native tests do not qualify the observer effect on CM5/B205mini: compare disabled/enabled stationary operation before takeoff.


## Sequential retention (September startup integration)

New captures retain successive numbered files without overwriting earlier data.
The filename's final decimal number is no longer limited to 0..7. `file_slot`
remains an internal descriptor slot and may repeat across files; the complete
filename identifies the file. New headers have `overwrites_available=0`.
The decoder also accepts older eight-slot captures and their overwrite markers.
Event IDs, payload meanings, timestamps and record schema version remain unchanged.
A missing clean footer or a recording-disabled diagnostic must not be treated as
complete recording. Unknown event IDs preserve all numeric fields for later decoding.

## Native recovery stream, schema version 1

Each worker supplies an inherited private AF_UNIX datagram socket to a
SCHED_OTHER monitor. Once per second and at orderly shutdown it attempts one
bounded JSON snapshot containing worker PID, sequence, source CLOCK_MONOTONIC
nanoseconds, send-drop count and observed values. A separate recovery journal
records receipt time, sequence gaps, policy transitions and action outcomes.
No RT producer formats JSON, sends on the socket or writes a file.

`rx_samples` and `tx_samples` count successful UHD samples, `search_attempts`
counts completed searches, `sync_successes` counts successful synchronization,
`rrc_messages` and `nas_messages` count task dispatches. `ue_slot_inputs`
counts submissions from the synchronized main loop; `ue_dl_completed` and
`ue_tx_completed` count completed PHY worker calls (not decoded packets). `rrc_state` is the OAI
enum; `pdu_accepts` counts decoded/config-matched accepts. `pdu_active` denotes
accepted control-plane context and is cleared at RLF/idle/detach; it does not
prove a functioning user plane. `rrc_hold_until_ns` is a monotonic lower bound
from observed T302/T301/T311 holds. Fields are independently sampled, not one
compound-coherent protocol snapshot. Unobserved fields are omitted.

`nas_reject` is one coherent uint64: generation bits 63..56, cause 55..48,
T3502-presence flag 47, policy 46..40, raw T3502 39..32, minimum wait seconds 31..0. Policy 1 permits
the implemented retry subset, 2 inhibits retry, and 3 marks unsupported or
malformed restrictions and also inhibits retry. Generation is worker-local.
The session retains the last explicitly supplied T3502 across worker replacements;
omission does not replace it with the default. The initial default octet 0x42
represents twelve minutes. A value does not encode
a subscription identity. The journal decodes this word before policy decisions.
For Service Reject the UE records the decoded cause and the raw T3346 octet
when present. A decoding failure leaves the cause unknown (0). Both cases
keep policy 3 because the UE does not implement a retry after Service Reject.

RX NAS events before type extraction have type -1 and the security result;
after successful validation/decryption a second event carries the type. TX
ciphertext is never interpreted as a type. Registration Request construction
with the security-container flag is not a second wire transmission. Numeric
metadata does not expose NAS payloads, keys, SUCI, GUTI or IMSI.

UE_NAS_COUNT records numeric counters and context-presence booleans only, never key bytes or pointers. Counts are local values at the named phase, not necessarily the sequence number of the adjacent wire message: TX generation may already have incremented UL COUNT, and RX validation may update DL COUNT. Compare before/after RX and construction/handoff events within one worker to diagnose context resets, replay or repeated registration. This is diagnostic evidence, not a security validation verdict.

`drb_context_active` is a native 0/1 observation of configured or resumed DRB
control-plane context. It clears on release, suspension, RLF and reset. Recovery
requires a prior PDU acceptance in the same worker before treating this as
restoration; it is not proof of packet or application delivery.


### TX sample buffers (47–48)

Managed NR gain bindings with flight logging emit these records for the first and
then every 64th admitted TX callback. ID47 scans every I/Q component of that
selected buffer before the backend converter, with an explicit 65,536-complex-
sample cap. Unselected/oversized buffers have no measurement. This is not complete
capture coverage and absence of an over-range observation does not prove absence
in other buffers. Disabled flight logging performs no scan.

- **47 RADIO_TX_LEVEL:** a=radio(0), b=requested first device-sample timestamp,
  c=complex sample count, d=converter component full scale, e=sum(I²+Q²) in raw
  integer codes over the whole buffer, f=(maximum absolute component <<32) |
  number of components outside [-full_scale, full_scale-1]. The sum uses64bits.
- **48 RADIO_TX_LEVEL_STATE:** a,b,c match47; d=backend return (including short
  count or negative error), e=pre-call hardware TX-gain readback in millidB,
  f=settings generation. Unknown e/f use INT64_MIN. The current TX-admission
  fence excludes gain-mapping retune during streaming; RX-only generations may
  advance without changing TX gain.

The decoder writes `radio_tx_level.csv`, joining only an unambiguous ordered
pair in one ring with equal radio/timestamp/count. Missing state is unavailable.
Mean digital power is e/(c*d²); this includes any silence in the selected buffer,
not only active NR symbols. A zero buffer has zero linear power and unavailable
finite dBFS. This is sample evidence before conversion, not measured RF power.
Backend acceptance (which may enqueue samples) does not prove physical emission.
Neither the scan nor logging modifies TX data, gains or recovery decisions.

### TX channel actuation evidence (49–52)

`RADIO_TX_POWER` is emitted by the managed channel-scale path for a PRACH,
PUSCH, PUCCH, or SRS request. Status values are 0 OK, 1 INVALID,
2 UNQUALIFIED, 3 MAPPING_REJECTED, 4 HEADROOM, and 5 QUANTIZATION. The
`applied` bit means that the software mapping wrote its selected samples; an OK
record with `applied=0` is an observe calculation and does not establish a
waveform mutation. It also does not prove a backend submission, RF emission,
connector power, gain settling, or calibrated output. The `estimated output`
value is the internal sample/profile mapping estimate named by the producer; it
is not a measured or emitted RF-power value. The Q30 coefficient is likewise an
internal digital scale.

`RADIO_TX_POWER_SAMPLES` records raw complex-sample energy and component peaks
for the exact channel span inspected by that invocation. Its input fields are
available for any status. Its output energy is valid only when the matching
power status is OK; a blank decoder cell is unavailable, never zero. The packed
peaks retain their raw integer values. `RADIO_TX_POWER_QUALITY` carries the
mapping's quantization fields only for an OK status. Profile uncertainty and
component full scale describe the local engineering profile used by the mapping;
they do not convert the record into a calibrated RF measurement.

`RADIO_TX_REJECT` is a separate admission/rejection record. Its reason describes
why managed TX was not admitted. `actuation requested` reports the requested
mode at the producer and can be false for observe mode; it does not establish
that RF hardware did or did not emit any samples. Unknown channels, reasons,
status bits, and boolean encodings are retained in typed CSV as raw or
`UNKNOWN_<value>` fields rather than coerced to a supported outcome.

The decoder writes one radio_tx_power.csv row for every ID 49 record and a
separate radio_tx_rejects.csv row for every ID 51 record. It joins ID 50 and
ID 52 only for an unbroken producer emission group: recorder ring, channel,
and SFN/slot context agree; sample sequence equals power sequence plus one;
and quality sequence equals power sequence plus two. The producer emits
49, then 50, then 52 synchronously, and the recorder assigns a global
sequence number to each registered-ring emit attempt before ring acceptance. A sequence gap can represent capture
loss or cross-ring interleaving; without a producer group ID either case leaves
the sidecar provenance unproven, so both evidence sets are marked ambiguous
and their typed columns remain blank. This permits sequential recorder files
when those exact sequence values continue. With no sidecars both statuses remain
missing; a partial, duplicate, or noncontiguous group is ambiguous. A negative
packed frame/slot context cannot be inverted reliably (for example, the current
generic producer uses frame and slot -1), so the decoder preserves it in
frame_slot_raw and leaves typed frame and slot blank. Generic events.csv retains
the original numeric records.

`RADIO_TX_REJECT` reason 6 (`POWER_CONTROL`) means the MAC could not calculate a supported channel-power request. The PUCCH MAC/PHY internal sentinel is `INT16_MIN`; it is not a dBm request. Absolute managed TX suppresses that channel and closes admission. Relative mode drops the unsupported PUCCH configuration before PHY; baseline waveform behavior retains its former zero-request fallback.

Event 53 `UE_TX_CONTROL` records MAC power-control context: a=channel (2 PUSCH, 3 PUCCH), b=SFN*1000+slot, c=serving-SSB pathloss dB, d=closed-loop adjustment state after calculation dB, e=provided eligible TPC delta dB, f=configured network p-Max dBm (`INT64_MIN` when absent). A provided delta can be suppressed by the existing saturation rule; it is not necessarily an applied increment. Configured p-Max is not the allocation-dependent P_CMAX. PUSCH records cover managed target-slot deferred calculations; baseline grant-time calculations have no such record. PUCCH records cover supported common and dedicated calculations. These rows are calculation evidence, not proof of PHY generation or RF emission. Compare channel/frame/slot and monotonic time with waveform records; the decoder does not invent joins across SFN wraps or producer rings.

Event 54 `UE_PATHLOSS_STATE` records the first observed serving-SSB pathloss availability and subsequent availability transitions at the UE UL scheduler. It does not record a transmitted channel or a new power request. Fields: a=availability (0/1), b=SSB index, c=RSRP dBm (`INT64_MIN` when the index or measurement is unavailable), d=configured SS-PBCH reference power dBm/RE, e=checked pathloss dB (`INT64_MIN` when unavailable), f=UE MAC state. The decoder writes `ue_pathloss_state.csv` with blank missing values. Unavailable pathloss defers new UL channel scheduling while elapsed protocol timers continue; subsequent valid measurement allows scheduling again. Recorder loss or starting capture after an observation can leave the transition history incomplete. Availability is a local arithmetic/input-validity condition, not proof of freshness, correct serving-cell association, RF emission, or calibration.


Events 55/56 record the actual serving-SSB PHY measurement qualification, including early rejection. Event55 `UE_SSB_MEASUREMENT`: a=SFN*1000+slot, b=SSBindex, c=gain generation (0 when managed context absent), d=raw mean squared SSS FFT-bin magnitude (digital units), e=accepted RSRP dBm or `INT64_MIN` on rejection, f=flags. Flags bits0..7 are respectively context present, raw gain context valid, level summary valid, generation current, gain normalization eligible, noise snapshot checked, noise snapshot current, and measurement accepted. Accepted means PHY eligible for reporting; it does not acknowledge MAC callback/table update. Noise-current has meaning only when noise-checked is true. Bits8, 9 and 10 respectively record PBCH decode checked, PBCH decode successful, and PBCH confirmation required. A managed measurement is committed only after the matching PBCH succeeds and gain/noise qualification passes. A stronger candidate that was not selected for decoding can be logged with confirmation required but not checked. Success without a check, or acceptance without required confirmation, is invalid evidence. Earlier records and the unchanged absent-context path have these three bits clear; that does not establish PBCH confirmation. Rejected RSRP stays blank, never zero or a fabricated value.

The immediately following event56 `UE_SSB_MEASUREMENT_CONTEXT` carries a=generation, b=first device sample tick, c=end-exclusive device sample tick, d=reported gain millidB, e=sampled peak component millidBFS, f=(near-rail component count<<32)|sampled component count. Missing gain/ticks/peak use `INT64_MIN`; a zero-valued peak in dBFS means full scale, not missing. These summaries come from up to64 evenly-spaced complex samples per radio read, conservatively aggregated over every intersecting whole read. Their coverage can exceed the SSB interval. Observed near-rail samples disqualify gain-normalized measurement; absence does not certify an entirely linear/unclipped RF waveform. Raw context validity is retained so overload AGC can still lower RXgain.

The decoder writes `ue_ssb_measurements.csv` and preserves every context separately in `ue_ssb_measurement_contexts.csv`. A context joins only a unique header and unique sidecar in the same ring, with sidecar sequence exactly header+1, matching generation, and nondecreasing monotonic timestamp. Sequence gaps, cross-ring interleaving, missing headers, and duplicates cannot create a false same-generation association; unproven columns stay blank. Recorder loss therefore reduces available context rather than implying clean measurements. The existing `ue_tx_control.csv` shows the MAC pathloss actually consumed later; no cross-thread/SFN-wrap join is invented.

### Event 57: RADIO_RX_PEAK_ENVELOPE

This additive event records the shared RX peak constraint when a policy decision
is logged and its envelope is valid. Payload `a` is the RX source (as in 45), `b`
is the gain generation, `c` is the context end sample tick, `d` is the retained
peak projected at the current RX gain in milli-dBFS, `e` is that reported RX gain
in milli-dB, and `f` is the envelope release rate in milli-dB per second. Existing
event 46 continues to record the current window's sampled peak; its meaning is unchanged.

The envelope holds the strongest input-referred observed peak with instantaneous
attack and a bounded gradual release (initial engineering setting 3 dB/s). RX gain
changes do not erase that evidence. The envelope limits positive gain steps;
instantaneous raw overload evidence still controls reduction. It is neither a
calibrated input-power measurement nor proof of unobserved sample headroom.

The decoder writes `radio_rx_peak_envelope.csv` independently. It does not join
across missing events or infer that a neighboring decision exists. Compare exact
ring, generation, context and sequence evidence when interpreting a recorded
constraint. `INT64_MIN` remains unavailable, not zero; historical captures without
57 have no envelope evidence.

### Relative TX events (58--64, 68)

These additive records describe `tx-power-mode = "relative"`, a digital envelope
selected only for managed TX. They do not revise IDs 49--52 or the existing
absolute-mode `radio_tx_power.csv`. The configuration is calibration-free:
the fixed device-reported analog gain is not RF-power calibration, and the
recorded requested/realized values in event 58 are dBFS rather than RF dBm.

For the current `AMP = 512`, component full scale 2048 configuration, event 60
records the -12.041 dBFS digital reference and native mapper coordinates -3..17.
Native reference 23 is fixed; the 6 dB engineering backoff creates the upper limit and
the fixed-point quality/EVM constraints create the lower limit. These
are digital engineering constraints, not a qualified profile, an RF output
range, conformance evidence, or a universal crest-factor certificate.

An actuating UE initializes a nonnegative offset from its first valid PRACH
request after standard Pcmin/Pcmax/p-Max bounding, before digital intersection:
`offset = max(0, native_minimum - first_nominal)`. It then freezes that offset
through retries and reconnects on the same cell/radio attachment. MAC sees
native bounds minus offset; all active UE channels pass selected nominal plus
offset to the unchanged native mapper. Idle zero writes do not initialize it.
An unsupported serving-PCI change faults the mapping and requires a new radio
attachment. The existing retune/operating-point restrictions remain; no live
reference replacement is performed. Other relative modes retain the native
envelope. Uncalibrated nominal coordinates and PCMAX are not verified RF dBm.

Event 68 `UE_TX_RELATIVE_ANCHOR` records this one-time publication: a=serving
physical cell ID, b=first standard-bounded nominal request, c=nonnegative offset
in dB, d/e=translated nominal minimum/maximum before per-channel intersection,
f=translated nominal reference (`23 - offset` for the current native envelope).
All are integer coordinates, not RF power measurements. A first request -26
gives offset 23, bounds -26..-6 and nominal reference 0. The decoder retains
each anchor independently and does not infer or join a neighboring event 60,
mapping, emitted waveform, or calibration. Missing event 68 leaves the origin
unavailable in captured evidence, rather than implying offset zero.

Event 62 is the UE MAC decision after intersecting its channel range with the
translated relative limits. It records the requested and selected nominal values, so an
analysis can distinguish ordinary MAC bounding from an exact mapper failure.
A network p-Max may reduce the applicable ceiling, but cannot change the frozen
offset or native dBFS reference. Event 58 then records the per-span mapping
result; status values are 0 OK, 1 INVALID, 2 UNQUALIFIED, 3 MAPPING_REJECTED,
4 HEADROOM, and 5 QUANTIZATION. Bit 8 says the mapping wrote selected samples.

An event 61 means a valid relative active occasion was zeroed as a whole after an
unusual peak/crest or quality preflight failure. It is an RF-gate failure for
that occasion, not proof of emission and not a radio-recovery action; subsequent
occasions remain eligible. Structural/admission failures such as an unsupported
layout or span remain managed-TX failures rather than relative erasures. Event
59 carries the mapping quality and event 63 carries input/output whole-span
sample evidence. Their unavailable output fields remain `INT64_MIN`.

The decoder writes `relative_tx.csv` as a standalone union of IDs 58--64 and 68. Each
record becomes one row with `record_type` `mapping`, `quality`, `configuration`,
`erasure`, `bounds`, `samples`, `admission_blocked`, or `anchor`; only its applicable columns are populated.
No cross-event join is attempted. Missing neighbors and `INT64_MIN` fields stay
blank, so this CSV never invents an RF measurement, a mapping, or complete
occasion coverage. Generic `events.csv` preserves the original raw records.

TX 49/50/52 association also accepts a bounded globally interleaved group when
every sequence in its span (at most 256 events) is uniquely present and all
intervening records belong to other producer rings. Same-ring interruptions,
duplicates, missing sequences, reordered timestamps, and larger spans remain
ambiguous. The output records `evidence_join_basis`, `evidence_group_sequence_span`,
and `evidence_interleaved_events`; this proof does not infer missing records from
a clean footer. Existing global-consecutive groups remain supported.

Event 64 `RADIO_TX_RELATIVE_GATE` records persistent UE admission blocking once
per second of host monotonic time, triggered by actual blocked scheduler calls: a=0 (UE), b=SFN*1000+slot, c=configured nominal
p-Max or INT64_MIN when absent, d=alternate p-Max or INT64_MIN when absent,
e=available digital minimum nominal, f=available digital maximum nominal.
Missing digital bounds are INT64_MIN. An alternate limit is unsupported by the
current MAC calculation; a ceiling below the digital minimum cannot admit TX.
This record identifies a blocked opportunity, not an emitted or erased waveform.
The decoder preserves it as an independent `admission_blocked` row.

For event 63, an unavailable output-energy field (`e == INT64_MIN`) also makes
the packed output peak unavailable. Its raw zero bits do not establish a zero
peak, especially in observe mode where failed preflight leaves samples intact.
The decoder keeps both output fields blank without requiring a neighboring
mapping record.

### gNB PRACH evaluation events (65--67)

`L1_nr_prach_procedures()` attempts three fixed records after each call to
`rx_nr_prach()` returns, including rejected candidates. This capture reuses the
already computed decision gates and precedes the noise-estimate update and
counter increment. It changes no threshold, detector, noise estimator or RACH
indication rule. Existing detailed `LOG_D` output remains available; these
records retain the same decision evidence independently of textual log levels.
No record means no retained evidence; it does not prove a non-evaluated occasion,
absence of a signal, or a complete capture. Recorder health/drop metadata still
determines the available coverage.

All three records repeat `a = SFN*1000 + slot` and the same packed `b`: gNB module
ID in bits 0..15, occasion index in 16..23, frequency index (`num_ra`) in 24..31,
and actual start symbol in 32..63. The start symbol includes the occasion's
duration offset. These are identifiers within a scheduled PRACH PDU; SFNs wrap
and are not unique sample timestamps.

Event 65 retains candidate RAPID and the strongest correlation energy, current
I0, and configured detection margin in their native integer 0.1 dB units. The
strict threshold test is `candidate_energy > I0 + configured_margin`; equality
rejects. The energy/I0 are digital detector metrics, with no RF dBm calibration
implied. The decoder retains raw integers and signed values divided by 10 for
the dB columns; it does not use signed quotient/remainder formatting.

For 65 and 66, `f` bits 0..15 contain RAPID, bits 16..19 respectively mean
noise ready, above threshold, RACH indication space, and accepted. Bits 20..31
are reserved and retained as unknown decision bits. Acceptance is the conjunction
of the other three flags; contradictory records are marked `INVALID_FLAGS`.
The decoder reports all failed gates as `NOISE_NOT_READY`,
`AT_OR_BELOW_THRESHOLD`, and/or `INDICATION_FULL`. These describe the evaluated
gates, not a new detector diagnosis. Event 65's upper 32 bits retain the actual
signed noise-estimate count. Event 66 repeats that count in `e` and instead uses
the upper 32 bits of `f` for the required count
(`NUM_PRACH_RX_FOR_NOISE_ESTIMATE`, currently 100). Decision rows leave the
required count blank; timing rows retain it independently.

Event 66's raw delay is the correlation-bin index before normalization; TA is
the unchanged detector output copied into the RACH indication on acceptance.
The corresponding TA time unit is `16 * 64 * Tc / 2^UL_numerology`. Rejected
candidates also retain these candidate timing values; the record does not imply
that a RACH indication or RAR was sent.

Event 67 records the configured format, PDU occasion count, restricted-set code,
sequence-length code (0 maps to 839, 1 to 139), NCS, PRACH SCS code and UL
numerology. Restricted set, SCS and UL numerology retain signed 32-bit values
from their packed fields; an unknown sequence-length code does not invent an
N_ZC. Bits 48..63 of `c` are reserved and retained as unknown configuration bits.
The SCS code is the detector's `prach_id->mu`, not a derived spacing in Hz.
No asynchronous radio gain snapshot is associated with this historical PRACH
buffer; these events cannot establish its exact gain or sample interval.

The decoder writes `gnb_prach.csv` as a standalone union: `decision`, `timing`
and `configuration` each occupy one row with only their applicable columns.
Source file/line, recorder ring, global sequence and recorder times are retained.
There is no cross-event join, including across matching identifiers after SFN
wrap. Missing fragments and `INT64_MIN` stay blank; an unavailable packed field
does not turn its raw zero bits into a RAPID, flags, count, or configuration.
Generic `events.csv` preserves the original numeric records.

### UE synchronization alignment (69)

`UE_SYNC_ALIGNMENT` is emitted when the synchronization actor result is accepted.
It records a=UE module, b=signed raw RX offset in samples, c=normalized forward
read/discard count, d=samples per radio frame, e=MIB decoded SFN, and f=skipped
frame count in bits32..63 plus the resulting receive SFN in bits0..31. Generic
`events.csv` retains each complete record independently. The frame carry from
normalizing a negative offset is included in the resulting SFN; skipped frames
retain their existing meaning. This is a digital frame/sample alignment record,
not an RF propagation-delay measurement or a host-clock synchronization claim.

RX decision source5 `GNB_ACQUISITION` uses raw sample level only when no fresh
qualified PUSCH reference is available. Reason11 `ACQUIRE_RESOLUTION` raises gain
toward a modest converter-resolution floor, with the existing peak, age, settle,
step and cooldown guards. It does not establish PRACH detection or signal SNR.

### Correlated radio timing (70-90, 123-124)

These append-only records are enabled by `flight = "log"` (or `--flight log`),
including when AGC is off. `radio_timing.csv` retains each event independently,
with raw packed fields, recorder ring/sequence and both host timestamps. The
schema adds no implicit packet association to asynchronous driver events. Missing
records remain missing; check the recorder footer and health records for loss.

| ID | Record | a, b, c, d, e, f |
|---|---|---|
|70|RADIO_TX_SUBMIT|radio type, raw requested device ticks, final ticks, sample count, OAI flags, total configured sample advance|
|71|RADIO_TX_QUEUE|radio type, final ticks, sample count, queue depth, action, discarded count|
|72|RADIO_TX_SEND|radio type, sender sequence, final ticks, requested count, metadata bits, channels|
|73|RADIO_TX_RESULT|radio type, sender sequence, final ticks, requested count, accepted count, outcome|
|74|RADIO_TX_ASYNC|radio type, raw UHD event code, channel, device ticks, validity bits, reserved0|
|75|RADIO_TX_REORDER|radio type, reorder timestamp, sample count, OAI flags, stage, stage detail|
|76|UE_TX_ORIGIN|radio index, UE, UE-relative ticks, firstTS origin, raw requested device ticks, count|
|77|RADIO_RX_DISCONTINUITY|radio type, first device tick, prior expected tick, received count, raw metadata error, validity bits|
|80|GNB_PRACH_WINDOW|occasion token, frame*1000+slot, occasion key, first DFT device tick, exclusive end tick, provenance flags|
|81|GNB_PRACH_LAYOUT|occasion token, DFT buffer offset, CP/repetitions packed, DFT length/TA offset packed, bin/antennas packed, sample rate Hz|
|82|GNB_PRACH_GAIN|occasion token, gain flags, historical generation, historical RX gain in millidB, first tick, exclusive end tick|
|83|GNB_PRACH_LEVEL|occasion token, first tick, end tick, mean power/full-scale² times1e9, peak component/full-scale times1e9, component counts|
|84|GNB_PRACH_DECISION_LINK|occasion token, frame*1000+slot, occasion key, RAPID/gates/count packed as65, energy0.1dB, I0/threshold packed|
|85|UE_TX_SCHEDULE|UE, sync epoch, extended TX slot, UE-relative TX ticks, estimated deadline ns, write count|
|86|UE_TX_DEADLINE|UE, sync epoch, UE-relative TX ticks, checker monotonic ns, signed lateness ns, error/flags packed|
|87|UE_SYNC_EPOCH|UE, sync epoch, first aligned symbol UE-relative ticks, receive SFN, estimated CFO Hz, samples/frame|
|88|UE_PRACH_SPAN|UE, frame*1000+slot, offset in starting slot TX buffer, generated sample count including CP, CP samples, DFT samples|
|89|UE_TX_ANCHOR|UE, sync epoch, UE-relative TX ticks, RX exclusive-end ticks, host monotonic ns at read completion, guard/rate packed|
|90|UE_TX_CHANNEL_CONTEXT|UE, sync epoch, frame*1000+slot, UE-relative TX ticks, channel code, preamble index|
|123|RADIO_TX_BURST_BOUNDARY|radio type, sender sequence, previous accepted end tick or INT64_MIN, new final target tick, requested count, boundary flags|
|124|RADIO_TX_START_RESULT|radio type, sender sequence, final ticks, requested count, accepted count, outcome|
|125|GNB_PUCCH_HARQ|RNTI/module/cell identity, received frame*1000+slot, HARQ PID, packed feedback outcome, raw UL CQI, HARQ round before update|

Event125 observes each handled HARQ bit in a received PUCCH format0/1 indication,
before MAC updates that HARQ process. Identity contains RNTI in bits0-15, module
in16-31 and cell ID in32-47; INT64_MIN means that identity is unavailable.
Outcome bytes0-5 contain raw HARQ value, confidence, bit index, HARQ bit count,
PUCCH format and indication bitmap respectively; bit48 marks random access.
MAC accepts only value0 with confidence0. Confidence1 contributes a DTX count
per HARQ bit, so two bits can represent one PUCCH reception. CQI remains raw;
255 must not be treated as a measured SNR. The round is captured before the
existing HARQ handler changes it. Failed feedback is retained and successful
feedback uses existing GNB_PDSCH sampling. This records received indications,
not missed indications or proof of UE transmission. Scheduled feedback in
event118 and UE ACK indications in event116 require an unambiguous session,
RNTI, frame/slot and HARQ association; SFN/PID reuse can make a join ambiguous.

All sample timestamps are sample counts, not ns. The USRP backend converts
device times using the common actual RX/TX rate reported by UHD; this can differ
slightly from the requested rate. That readback is not a calibrated oscillator
measurement. PHY frame geometry and the UE host deadline estimate retain the
nominal configured rate. UE reorder timestamps are relative to `firstTS`;
gNB reorder timestamps already use
the radio domain. Event76 is the explicit UE conversion. Event70 then records
both command-line and backend TX sample advance. The final UHD timestamp is not
necessarily the original PHY timestamp. Radio type is not a globally unique
radio identity: use the session manifest/device serial and recorded radio index.

Queue actions 1, 2 and 3 mean enqueue, dequeue and overflow discard. A successful
enqueue or reorder return does not prove that UHD sent the samples. In the
reorder ring, stage 0 records an incoming interval. Stage 2 records a block
passed to the radio or RF simulator, with its start timestamp in the detail
field. Stage 4 records an inactive interval skipped by the hardware driver.
RF simulation still receives zero samples for that interval. Stage 5 records
a request to clear the ring. The ring can split or combine incoming intervals.

Older captures also use stages 1 and 3 for queue insertion and dispatch,
6 for queueing a cancelled interval, and 7 and 8 for retiring it immediately
or from the queue. Stage 7 carries the previous expected timestamp. Stages
1, 3, 6 and 8 carry the queue index.

Send metadata bits are1=timed,2=start-of-burst,4=end-of-burst. Send outcome0 is
normal return;1 is exception, for which accepted count is `INT64_MIN`/unavailable.
Shutdown EOB uses sequence-1; a runtime EOB uses the following payload's sender
sequence. Both request one zero padding sample with untimed EOB metadata.
Return of the requested count establishes driver acceptance only.
On X300, a separate runtime EOB reserves its padding sample at the known
previous accepted end. Payload requests at or before that position return zero
without a UHD payload send. Later requests retain their original timestamps;
positive acceptance clears the reservation. This prevents padding overlap,
but does not establish sufficient FPGA turnaround time.
An asynchronous time error or underflow is recorded individually
without inventing a one-to-one association with that send. Async bits1=timestamp
present,2=successful conversion to nonnegative device ticks. Missing or invalid
times use `INT64_MIN`. Async device timestamps retain UHD's semantics and are not
a measurement of host queue residence or a calibrated RF emission timestamp.

Event123 is emitted only when the serialized sender plans to close an already
open burst, immediately before the EOB call. It snapshots the previous accepted
end before async-error handling can invalidate it. Boundary flag values are
1=caller first,2=caller last,4=previous end valid,8=current-burst underflow consumed,
16=positive-count target differs from a valid previous end,32=previous end unknown,
64=empty END request,128=current-burst time error consumed. The valid flag is
authoritative even if the stored endpoint
equals `INT64_MIN`; without it, the decoder marks the previous end unavailable.
The new target and previous end use the same device-sample tick scale as the
sender's actual-rate UHD timestamp conversion.
Several reason flags can be set together; they are observations, not exclusive
causal diagnoses. A planned close does not establish that UHD accepted it.

Event124 records each actual timed SOB result, including full and short returns
and exceptions, before event73 sampling. Outcome0=returned,1=exception, with an
unavailable accepted count for exceptions. Normal payloads and untimed EOBs do
not produce124. Events123/124 bypass routine sampling and retain the recorder's
critical reserve by default; full rings or writer failure can still lose them.
Existing event73 schema and sampling remain unchanged. These records establish
sender decisions and host-side driver acceptance, not FPGA or RF delivery.

RX discontinuity bits are1=metadata time present,2=tick conversion valid,
4=prior expected tick valid,8=out-of-sequence,16=short read. This is exception
telemetry, not a continuous IQ recording. Inference from absence requires intact
recorder coverage; host/outer-read continuity cannot prove the integrity of every
sample inside a returned buffer.

The UE sync epoch increments after successful sample realignment. It is local
to the process and survives repeated SFNs within that process. Event85 extended
slot uses the existing HFN/SFN; this is diagnostic identity, not an independently
verified clock. Event90 immediately precedes PRACH generation on the same
producer. Event88 records the generated buffer span; power events43/49/58/63
supply existing request, mapping and energy evidence. Together with85/76/70,
these allow reconstruction of the intended PRACH radio interval. Do not join
repeated frame/slot values alone across epochs, restarts or missing records.

Event86 f stores unsigned error code in bits32..63 and OAI burst flags in0..31.
Error0 plus available checker time establishes a valid estimate; negative
lateness means headroom. `INT64_MIN` can be valid signed lateness, so the decoder
uses the separate error/time validity rather than treating every such value as
missing. Event89 f packs guard samples in32..63 and samples/subframe in0..31.
Missing anchors/deadlines use `INT64_MIN`. The estimate is based on host
`CLOCK_MONOTONIC` at RX completion and the received block endpoint. Unknown RX
buffering/transport latency can make it optimistic; CFO processing, reorder
waiting, write-thread queues and device transport occur later. Event86 therefore
means **estimated host deadline**, never a proven hardware deadline.

Records are bounded fixed-size producer operations. Detailed timing records
cover every scheduled/transmitting interval and every send; they can substantially
increase disk use versus sampled RF summaries. The asynchronous recorder rotates
files without overwriting earlier records and stops recording at its configured
free-space reserve. Optional total-size limits still apply; budget storage from
the measured event/file rate of the intended configuration. Compare enabled and
disabled runs before attributing small timing changes to the radio algorithm.

PRACH token80–84 packs an RU-local, monotonically increasing occasion sequence
in bits8..62 and RU index in0..7. Unsupported/exhausted tokens use `INT64_MIN`;
they must never be joined together. Window flags are bit0=layout available,
1=covered by contiguous outer reads,2=local RF path,3=SISO extraction,
4=internal backend-fragment continuity unknown. The window excludes CP and
covers the DFT repetitions actually consumed. Frame-buffer coverage is reset
on wrap, discontinuity, discard or incomplete read; unsupported fronthaul paths
do not fabricate a local-device timestamp. The mapping does not certify ChEm
latency or propagation delay.

Layout81 c packs CP in0..31/repetitions in32..63; d packs DFT length in0..31 and
signed TA offset in32..63; e packs signed starting bin in0..31, first antenna in
32..47 and antenna count in48..63. Gain82 flags bit0=history present,
1=valid finite historical gain,2=level summary valid,3=outer-read coverage.
Only a supported SISO interval uses the matching history lookup. Gain readback
is not calibrated received power. Level83 summaries conservatively include
whole intersecting reads, not only PRACH samples; counts pack sampled components
in0..31 and near-rail components in32..63. Unavailable fields remain blank.
Decision84 repeats the actual detector inputs and gate result with the exact
token, avoiding ambiguous joins after SFN wrap; f packs signed I0 in0..31 and
signed threshold in32..63. Detection decisions are unchanged.


### PRACH preparation and linear detector evidence (91, 100-105)

| ID | Record | a, b, c, d, e, f |
|---|---|---|
|91|UE_PRACH_LUT|UE, frame*1000+slot, prepared-waveform hit bool, waveform samples including CP, DFT samples, generator amplitude before flight TX scaling|
|100|GNB_PRACH_CORRELATION_RAW|occasion token, linear RAPID/root offset packed, raw delay/absolute IFFT bin packed, raw peak energy, raw full-IFFT energy sum, IFFT bins/receive antennas packed|
|101|GNB_PRACH_CRITERION|occasion token, selected reference mode, configured threshold0.1dB, legacy EWMA before update0.1dB, selected candidate legacy-normalized energy0.1dB, criterion flags|
|102|GNB_PRACH_REPETITION|occasion token, repetition index, full-root peak bin, raw peak, raw full-IFFT sum, signed complex correlation at the combined linear winner's absolute bin packed|
|103|GNB_PRACH_COMBINING|occasion token, snapshot flags/repetition mask packed, repetitions, coherent c16 wrap count, PRACH format, receive antennas|
|104|GNB_PRACH_REPETITION_SPECTRUM|occasion token, repetition index, extracted spectral energy sum, spectral peak energy, sequence bins, spectrum-valid bool|
|105|GNB_PRACH_COMBINED_SPECTRUM|occasion token, coherently combined spectral sum, sum of individual repetitions' spectral sums, repetitions, coherent c16 wrap count, sequence bins|

Event100 b packs linear RAPID in bits0..15 and root-table offset in16..63;
its c packs delay within that preamble window in0..31 and absolute IFFT bin
in32..63; f packs full-IFFT bin count in0..31 and receive-antenna count in32..63.
Energies are exact integer-code squared sums after fixed-point correlation,
before division by IFFT size/antennas or conversion to decibels. The reference
uses all 1024 long or 256 short IFFT bins, not the839/139 extracted sequence
bins and not just the candidate search window. `peak_mean_db` in
`radio_timing.csv` is `10*log10(peak*bins/total)` when both energies are positive;
otherwise it is unavailable. These units are not dBm or calibrated SNR.

Mode0 in101 selects legacy peak-versus-EWMA acceptance; mode1 selects the
experimental per-occasion peak/full-IFFT mean. Flags are bit0=noise-ready,
bit1=legacy-threshold-pass, bit2=normalized-threshold-pass,
bit3=selected-threshold-pass, bit4=accepted, bit5=normalized precision admission.
Precision admission requires peak>=bins*antennas, preserving the first nonzero
legacy normalized power unit. Normalized acceptance additionally requires
positive total and `peak*bins > total*10^(threshold/100)`; negative thresholds
are rejected. The reference's statistical meaning changes with mode1 even
when the numeric threshold stays150 (15dB). Rounded symmetric Q15 root products
are used in mode1; legacy products remain in mode0. The legacy comparison in
mode1 uses that mode's selected candidate and correlation arithmetic; it is
not a simultaneous rerun of the entire legacy correlator. Conversely event100
in mode0 identifies the exact linear winner, which may differ from the
legacy winner due to decibel quantization ties. Events65/66/84 retain their
existing energy/TA fields but their pass/accepted bits describe the selected
criterion; interpret them with101 rather than subtracting I0 in mode1.

Repetition snapshots cover local RU SISO long formats0-3. Event103 b uses
bit0=snapshot-allocated, bit1=layout-valid, bit2=all-repetitions-captured, with
the captured repetition mask in16..63. Its c and d are unavailable when their
support/validity is absent. These flags describe extraction/snapshot completeness,
not the independent radio-read continuity and gain validity in80-83. Repetitions
are correlated only for event100's winning root, with the same mode-specific
root product as the combined correlator. Event102 reports each repetition's
own full-root peak and its complex value at the combined linear candidate bin;
f packs signed16-bit real in0..15 and imaginary in16..31. It does not assert
that each repetition's own peak identifies the same preamble. Comparing complex
values at the common bin allows cancellation analysis without mistaking different
peak locations for a phase pair. If the combined peak is zero,102 is absent,
while104/105 can still show nonzero individual and zero combined spectra.

A coherent wrap counts a spectral-bin addition for which either component
exceeds signed16-bit range; it is not an ADC clipping count. The original
coherent summation is retained. Comparing105's combined/separate energy ratio
must account for these wraps, repetitions, CFO/phase, timing, RX context and
fixed-point rounding; it is not by itself proof of a channel-emulator defect.
Unsupported paths emit103 with incomplete/unavailable fields and no invented
repetition values. Tokens are process-local and missing tokens remain unavailable;
never join SFN/slot alone across restarts or wraps. Check footer loss and record
coverage before inferring anything from a missing fragment.

### UL retirement, relative PRACH ramp and radio stop (106-109)

| ID | Record | a, b, c, d, e, f |
|---|---|---|
|106|UE_UL_RETIRE|UE, frame, slot, reason, reason-specific previous value, reason-specific current value|
|107|UE_PRACH_POWER_INPUT|raw protocol power request, preamble target, pathloss, ramp counter, ramp step dB, configuration generation|
|108|UE_PRACH_RELATIVE_RAMP|first selected coordinate, first raw request, current raw-request delta, unbounded relative coordinate, selected coordinate, saturation direction|
|109|UE_RADIO_STOP|radio index, direction (1=RX), requested samples, returned samples/error, device ticks or unavailable, receive origin initialized bool|

Event106 reason1 retires a deferred PUSCH prepared under a previous configuration
generation; e/f identify the old/current generations. This is a target-slot
decision, not a terminal radio fault. Reason2 retires an overlapping PUSCH in
common-PUCCH recovery when whole UCI-on-PUSCH setup is missing: e is the retired
FAPI PDU type, f is a mask (ACK=1, CSI=2, positive SR=4). The current common
resource path carries HARQ; the mask reserves the other meanings explicitly.
Event107 uses `INT64_MIN` for unavailable protocol inputs.
Event108 records the relative algorithm `first_selected + raw_now - first_raw`,
clipped to the current admissible bounds; saturation is -1/0/+1 for lower/none/upper.
The first values reset with each random-access procedure. Relative coordinates
are not calibrated RF power in dBm; changing hardware, digital reference or
calibration requires a new experiment, not reinterpretation of old coordinates.
Event109 is emitted once when an unexpected incomplete radio read requests a
coordinated stop. It does not claim that all worker shutdown operations completed.
An unavailable timestamp stays unavailable; a short read cannot initialize the
RX origin or be passed to PHY processing as a full block.

### Scheduled PUSCH detection and results (110-111)

These records also cover temporary RNTIs during Msg3, before established-UE MAC
statistics exist. Each record retains its own source timestamp; the decoder
does not join repeated SFN/slot/RNTI values across wraps, processes or missing
records. They are included in `radio_timing.csv`.

| ID | Record | a, b, c, d, e, f |
|---|---|---|
|110|GNB_PUSCH_DETECTION|frame*1000+slot, RNTI, linear signal power total, linear noise power total, threshold in0.1dB, detected0/1|
|111|GNB_PUSCH_RESULT|frame*1000+slot, RNTI, packed allocation, raw FAPI UL CQI, raw FAPI timing advance, packed outcome|

Event110 is emitted before the DTX path replaces the stored signal power with
the noise estimate. The totals are the existing receiver's unsigned32-bit
internal power values, without RF calibration. Detection uses the production
`dB_fixed_x10(signal) >= dB_fixed_x10(noise) + threshold` comparison. The decoder's
`10*log10(signal/noise)` is a derived diagnostic ratio when both totals are
positive; it does not replace that quantized comparison. Zero totals leave
the ratio unavailable.

Event111 allocation bits0..7 are HARQ ID,8..23 RB start relative to the BWP,
24..39 RB count,40..47 layer count and48..56 BWP start. Outcome bit0 is CRC
failure, bit1 DTX, and bits16..31 raw FAPI RSSI.
The DTX path sets RSSI to0; this is an unavailable measurement, not measured
0dBFS. CQI and timing advance retain the producer's FAPI encodings and sentinel
values. The decoder preserves unknown bits. CRC failure with DTX clear means
the receiver attempted decoding; DTX means the detector rejected the signal.
Neither a failed CRC nor the absence of a matching result proves that the UE
did not transmit. No packet payload is recorded.

### Repeated TX asynchronous records

The writer retains the first event74 in a consecutive same-ring run. Identical
device/code/channel/flags repetitions may be combined for up to100ms into
`kind="async_repeat_summary"`. This JSON record contains `event=74`, `ring`,
`device`, `code`, `channel`, `flags`, `repeat_count`, `sequence_first/last`,
`mono_first_ns/last_ns`, `device_ticks_first/last`, and `payload_truncated=0`.
Its count and ranges cover **only suppressed repetitions**, excluding the
separately retained first event. Device ticks may be `INT64_MIN` when unavailable.
No intermediate timestamp distribution is retained. A key change, another event
on the same ring, the window boundary, idle writer flush or clean shutdown
flushes pending repetitions. Alternating keys may remain fully detailed.

This is asynchronous file-output aggregation, with unchanged fixed-size producer
records. Counts describe records consumed from the ring; ring loss, writer
failure and missing final footer remain separate limitations. Native radio-health
counters remain independent. The decoder writes `radio_tx_async_repeats.csv` and
reports `async_repeated_records` separately from raw `event_counts`; add that
count to raw RADIO_TX_ASYNC records when counting retained async observations.
Do not infer each suppressed event's exact sequence or timestamp from endpoints.

### UE relative uplink reference translation (115)

`UE_TX_RELATIVE_TRANSLATION` records each relative-mode PRACH, PUSCH, PUCCH or SRS
power selection using the existing per-RA PRACH reference. The six fields are:

| Field | Meaning |
| --- | --- |
| `a` | Channel: 1 PRACH, 2 PUSCH, 3 PUCCH, 4 SRS |
| `b` | Raw channel request, including its current power adjustment state |
| `c` | Reference correction: first selected PRACH coordinate minus first raw request |
| `d` | Translated, unclamped request (`b + c`) used for selection and PUSCH PHR |
| `e` | Current effective lower bound |
| `f` | Current effective upper bound |

The correction is a dB difference. Requests and bounds are uncalibrated relative
coordinates, not measured connector dBm. Event 62 retains the selected value
(its PRACH request field remains raw for compatibility; use 115 for translation);
58/59/63 retain the actual digital mapping and quality results. Correlate within
one process attempt and producer sequence, retaining recorder-loss indicators.
This event does not establish successful RF delivery or a hardware gain change.

### PDSCH decoding, receive context and RLC failure (116-119)

These records separate the UE decoder result from the ACK actually delivered to
MAC, and retain the corresponding gNB grant and UE sample-gain context. They do
not change decoding, HARQ ownership, ACK generation or gain decisions. Normal
observations use sampling groups 10 and 11; failed CRC, unexpected ownership,
decoder errors and retransmitted gNB grants force selection. Event 119 uses
group 12 to retain the first eight callback occurrences per producer thread,
then sample repeated notifications. Loss and intentional reduction remain
separate. No packet contents or soft buffers are recorded.

| ID | Record | a, b, c, d, e, f |
|---|---|---|
|116|UE_PDSCH_RESULT|identity, sync epoch, extended RX slot, packed result, coding, geometry|
|117|UE_PDSCH_RX_CONTEXT|same identity, sync epoch, extended RX slot, gain generation, RX gain in0.001dB, sample/owner context|
|118|GNB_PDSCH_GRANT|RNTI/PCI identity, frame*1000+slot, HARQ state, coding, geometry, feedback frame*1000+slot|
|119|RLC_FAILURE|UE ID, gNB bool, SRB bool, bearer ID, RLF handler present bool, reason (1=max retransmissions)|

For116/117, identity bits0..15 contain UE ID,16..31 RNTI,32..39 codeword,
40..47 RNTI type and48..55 stage:0 after decoding,1 at RX indication,2 decoder
early return,3 outer inactive/owner guard. Extended RX slot is
`(HFN*1024+SFN)*slots_per_frame+slot`; invalid coordinates/epoch use `INT64_MIN`.
This tuple, process attempt and timestamps identify records; never join using
SFN alone across wraps or process restarts. The decoder leaves records independent.

Event116 result bits0..4 contain HARQ PID,5..12 pre-decode round,13..14 RV,
15 UE new-data decision,16 first_rx,17 soft-buffer clear requested,18 segment check performed,
19 segment success,20 global CRC check performed,21 global CRC success,
22 all-zero PDU rejection,23 current decodeResult,24 owner matches this slot,
25 actual indication ACK,26..28 reason,29 segment-count fields valid.
Reasons are0 normal,1 late owner,2 unsupported segment count,3 invalid coded-bit
count,4 decoder returned an error,5 inactive HARQ. With reason4, bits32..63
hold the signed32-bit decoder return; otherwise valid segment fields occupy
32..47 processed segments and48..63 code-block count. Bits30..31 are reserved.
The ACK is available only at stage1; unchecked CRC results are unavailable.
Bit17 records the decoder parameter requesting a clear, not proof that every
soft buffer was cleared. An early return can prevent the request from reaching
the decoder, and a decoder error can leave processing partial. This request is
unavailable at stages1/3; all-zero PDU rejection is available only at stage0.
At stage1, first_rx/round/decodeResult describe the then-current HARQ state,
not a second decoder execution. Stage2/3 do not imply decoding occurred.
The UE new-data decision is the MAC interpretation supplied to PHY after NDI
toggle handling (and any local new-data override). It is not the raw DCI NDI
bit; do not compare it numerically with event118's transmitted NDI.

Event116 coding has TBS in bits0..23 (bits), coded-bit count G in24..47 and
DMRS symbol mask in48..61. Stage1 retains only TBS; G, DMRS and geometry are
unavailable. Invalid packed words use `INT64_MIN`, never silently truncated data.
Event117 uses the immutable receive sample context, not a fresh hardware query.
Its context low32 contains the armed owner `SFN*1000+slot` (`UINT32_MAX` absent);
bits32..37 are present, valid, level-valid, any near-rail component, finite gain,
and measurement-valid. Missing/nonfinite gain or unavailable generation uses
`INT64_MIN`. The paired116/117 decoder records share one admission decision.

Event118 identity packs RNTI in0..15 and PCI in16..31. HARQ PID/round/RV
use the same low15 result bits as116; bit15 is the gNB's transmitted NDI.
Coding packs TBS bits in0..23, raw FAPI
target-code-rate in24..39 and DMRS mask in40..53. Feedback coordinates are the
scheduled PUCCH occasion, not proof that feedback arrived. Codeword0 is recorded.
When PUCCH is scheduled, events 118 and 125 use the feedback frame and slot,
RNTI and HARQ process for sampling. Retransmissions and unsuccessful feedback
can also be retained independently. Use the complete HARQ counters for BLER.

The shared geometry word in116/118 packs RB start0..8, RB count9..17,
BWP start18..26, BWP size27..35, start symbol36..39, symbol count40..43,
MCS44..48, modulation order49..52, layers53..56, MCS table57..58,
LDPC base graph59..60, DMRS type61 and resource allocation type62.
All are the producer's raw configuration values. The UE receives a post-mapping
allocation while the gNB records its grant; compare allocation type and mapping
before interpreting differing RB fields. These fields alone cannot establish
the cause of a failed transport block.

### Selected PDSCH PHY inputs (120-121)

Event120 accompanies selected UE116/117 records when a PHY configuration is
available; it is absent at RX indication. Event121 accompanies selected gNB118
grants. They add no independent selection, PHY decision or sample scan. They
retain the actual work-item scalar inputs, not reconstructed RRC defaults.
Individual queue admission remains separate: shared selection does not guarantee
all records survive overflow. Check loss and identity before joining.

For120, a/b/c are the same identity/epoch/extended RX slot as116. For121,
a/b/c are the same identity/frame-slot/HARQ state as118. In both records:

- d packs data scrambling ID in0..15, DMRS scrambling ID in16..31, DMRS port
  bitmap in32..47, nSCID in48..55 and reference point in56..63. An invalid
  nSCID/reference-point value makes this word unavailable (`INT64_MIN`).
- e packs CDM-group count in0..7, raw VRB mapping in8..15, PDU bitmap in16..31
  and CSI-RS rate-match count in32..39. The gNB PDU has no such CSI count;
  255 means unavailable. PDU bitmap bit0 identifies PTRS presence. UE mapping
  is its enum value, while gNB mapping uses the FAPI encoding; compare their
  meanings before interpreting nonzero values. Invalid UE enum width yields
  an unavailable word.
- f packs the raw TBSLBRM value passed to the coding implementation in0..31
  and raw target code rate in32..47. Remaining bits of e/f are reserved.

These inputs supplement the DMRS positions/type and allocation already in116/118.
They do not prove that a scheduled gNB PDU was transmitted, independently verify
soft-buffer clearing, or measure PDSCH signal quality.

### Selected decoder-input LLR samples (122)

Event122 accompanies selected stage0 UE116 decode results when the descrambled
LLR input buffer is available. It is read after the LDPC backend returns, before
the owning work item releases the buffer. The current segment backend reads
that buffer without modifying it. Other backends must be checked before assuming
the recorded values equal their input. No LLRs or radio decisions are changed.

The first three words identify the same UE/codeword/stage, synchronization epoch
and extended RX slot as116. With G input values and N=min(G,64), the sampler reads
indices floor((2i+1)G/(2N)) for i=0..N-1. This bounded sample is not a complete
codeword distribution and can miss localized or periodic faults.

- d packs N in0..15, zero count in16..31, magnitude<=1 count in32..47, and
  signed16-bit rail count (-32768 or32767) in48..63. Zero is included in the
  magnitude<=1 count.
- e is the sum of absolute sampled magnitudes, evaluated in32bits.
- f packs signed16-bit minimum in0..15 and maximum in16..31; upper bits reserved.

The decoder reports mean absolute magnitude only for valid counts. Missing122
does not mean zero LLRs: selection, unavailable stage/input and recorder loss
must be distinguished. These are integer decoder units, not calibrated power,
SNR, EVM or a proof of correct LLR signs. The sample is collected only after the
existing116 selection, with no additional sampling state or dynamic allocation.

### Portugal recovery additions (events 126–128)

Older event fields remain unchanged. All three events retain host monotonic/UTC
timestamps, source sequence and recorder-loss accounting.

| ID | Name | a | b | c | d | e | f |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 126 | UE_TA_AGGREGATE_APPLIED | UE | preparation frame*1000+slot | signed internal command (net adjustment +31) | samples before | samples after | samples per millisecond |
| 127 | GNB_UL_MAC_REJECT | RNTI | frame*1000+slot | HARQ PID or -1 if unavailable | PDU bytes | 1 for Msg3/MsgA, 0 otherwise | reserved zero |
| 128 | PDCP_RX_STATE | PDCP UE ID | bearer/role identity | last received SN | RX_DELIV COUNT | RX_NEXT COUNT | cumulative discarded PDUs |

Events 112 and 126 record when the UE updates its timing advance. In the
time-domain UE the recorded slot normally precedes the affected uplink slot
by one slot for RAR and two for ordinary commands. A large adjustment can
take several sample blocks. These events alone cannot give the time of the
first adjusted sample on the radio. The split UE reports the slot it sends
to Low-PHY.

Event128 identity bits0/1 are is_gNB/is_SRB; bits16..47 are bearer ID. Other bits
are zero. PDCP UE ID is not necessarily a radio RNTI. Last SN can describe the
preceding packet if the current input was rejected before its header was decoded.
No payload or security keys are recorded.

Sampling groups16/17 cover MAC rejection and PDCP state. Balanced mode retains
the first eight observations per emitting thread/group and a 1-in-64 key cohort
thereafter. A forward PDCP receive gap forces observation; full detail selects
all. Timers can change PDCP state between receptions, so event128 observes state
after a receive call rather than every timer transition.
