# OAI Flight Logging and Recovery

For the short setup and command guide, start with [READMEsummary.md](READMEsummary.md).

## Run a Flight Test With Two or Three Computers

Choose the pair of configuration files that matches where the 5G core (5GC) runs.
Both setups start the gNB and nrUE with just `-O`. The only extra command during a
test is on a **separate core computer** if you want to collect its logs.

| Where the core runs | gNB and nrUE filename ending | Who collects core logs? |
|---|---|---|
| [On the gNB computer](#using-the-gnb-computer-for-the-core) | `.x310.flight.conf` | The gNB starts collection with `logx`. |
| [On a third computer](#using-a-separate-core-host) | `.x310.remote5gc.flight.conf` | Run `flight_auxiliary.py` on that computer. |

### Before the First Run

1. Build both modems from the **same commit**. Run the commands below from the
   repository root on each computer. The nrUE resolves its `uecap_file` path
   from this directory. Keep the matching `tools/flight_test/` directory in place.
2. Check the [n28 X310 profiles and capability XML](../../targets/PROJECTS/GENERIC-NR-5GC/CONF).
   The examples use one antenna, 25 PRBs, 765.750 MHz downlink and 710.750 MHz
   uplink. Set the USRP addresses, subdevices, clock sources and gains for your
   hardware. The example uses an attenuated cable. Check the RF connections and
   power limits before transmitting. The profiles do not configure an emulator.
3. Start the core as usual. Check the gNB's PLMN, tracking area and slice, then
   match the nrUE's `uicc0` subscriber, DNN and slice to the core. Replace the
   example subscriber with your lab settings. Keep subscriber credentials private.
4. Check for Python 3, iperf3 and dumpcap on both radio computers. Use an iperf3
   version that supports bidirectional UDP. Leave port 5201 free on the gNB and
   allow both TCP and UDP on the test path. The collector needs permission to
   run dumpcap and to read Docker logs wherever it collects core logs.
5. Synchronize the computer clocks before the run when possible. All four
   profiles use `flight-run-id = "takeoff1";`. For the next experiment, append
   `--flight-run-id takeoff2` to **both** modem commands and use `--run-id takeoff2`
   on a separate core. This label helps you match recordings across computers.
   Each launch creates a new directory even if you reuse a label.

The profiles enable logging, filtered packet capture, automatic recovery, local
HTML reports and [bidirectional iperf3 traffic](#automatic-udp-traffic) at
1.1 Mbit/s per direction. They also enable [continuous RX gain control](#gain-observations)
and [relative TX power control](#managed-tx-power-modes). The nrUE's `agc = 0;`
disables the older gain control during cell search. The flight controller uses
`agc-mode = "continuous";` and `agc-directions = "both";`.

### Using the gNB Computer for the Core

1. On the gNB computer, check the core bridge address. The example uses
   `192.168.70.129/26` for both `GNB_IPV4_ADDRESS_FOR_NG_AMF` and
   `GNB_IPV4_ADDRESS_FOR_NGU`. The AMF container has its own address,
   `192.168.70.132`. Set `flight-traffic-bind` on the gNB and
   `flight-traffic-peer` on the nrUE to the same reachable gNB address
   (`192.168.70.129`, without the prefix length).
2. Start the gNB. Its `logx` setting collects logs from `oai-amf`, `oai-smf`
   and `oai-upf` in the gNB session's `auxiliary/` directory. If your containers
   have different names, [select the actual sources](#core-logs-and-packet-capture).
   No separate core collector is needed.

   ```sh
   sudo cmake_targets/ran_build/build/nr-softmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.n28.25prb.x310.flight.conf
   ```

3. Once the gNB has connected to the AMF, start the nrUE on the other computer.

   ```sh
   sudo cmake_targets/ran_build/build/nr-uesoftmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.flight.conf
   ```

4. [Check traffic and save the reports](#check-traffic-and-save-the-reports).

### Using a Separate Core Host

1. On the gNB, use the gNB computer's own LAN address and prefix for
   `GNB_IPV4_ADDRESS_FOR_NG_AMF` and `GNB_IPV4_ADDRESS_FOR_NGU` (here
   `10.6.61.10/23`). Set `flight-traffic-bind` on the gNB and
   `flight-traffic-peer` on the nrUE to `10.6.61.10` without `/23`.
   The nrUE reaches that server through the UE data tunnel and the UPF.
   The nrUE does not need to be on the gNB's Ethernet network.
2. Check routing in both directions. In this example the core computer
   (`10.6.61.8`) routes traffic to the AMF (`192.168.70.132`, SCTP 38412)
   and UPF (`192.168.70.134`, UDP 2152). Keep `amf_ip_address` pointed at
   the reachable AMF. If the gNB also has a Docker bridge with the same
   subnet, verify which computer receives the packets. The UPF must reach
   the gNB's N3 address. The traffic server needs a return route to the UE
   address pool unless the UPF translates the UE source address. The profiles
   leave routing and firewall settings unchanged.
3. **On the core computer**, start the collector before the gNB if you want
   AMF, SMF and UPF logs and a packet capture from that machine. You only need
   Python 3, the matching `tools/flight_test/` files, Docker log access and
   dumpcap for `--pcap`. No OAI radio build is needed there.

   ```sh
   sudo python3 tools/flight_test/flight_auxiliary.py \
     --output "$HOME/flight-captures/core" --run-id takeoff1 \
     --duration 600 --core-logs amf smf upf --pcap
   ```

   The 600 seconds start when you launch the collector. Allow time for setup,
   the test and shutdown. Increase `--duration` for a longer run or press
   Ctrl-C to finish early. The collector prints the exact `auxiliary-*` directory
   when it exits. It leaves the running core services alone. Skipping this step
   still gives you both radio reports, without the remote core logs.
4. **On the gNB computer**, start the gNB. These profiles use `log` because
   the core containers are on the third computer.

   ```sh
   sudo cmake_targets/ran_build/build/nr-softmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.n28.25prb.x310.remote5gc.flight.conf
   ```

5. **On the nrUE computer**, start the nrUE once the gNB has connected to the AMF.

   ```sh
   sudo cmake_targets/ran_build/build/nr-uesoftmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.remote5gc.flight.conf
   ```

### Check Traffic and Save the Reports

1. Wait for the nrUE to establish a PDU session and obtain an IP address on
   `oaitun_ue1`. Look for `[TRAFFIC]` **receiver** lines with nonzero rates
   on the gNB (uplink) and nrUE (downlink). The tunnel address alone does
   not prove data reached both ends. If traffic is missing, check the peer
   address, port 5201 and the return route through the UPF.
2. Press Ctrl-C on the nrUE, then on the gNB. Stop the separate core collector
   last if it is still running. Let each command finish writing its files.
3. Look for `[FLIGHT] local timeline report` at the end of each modem's output.
   The default parent directory is
   `cmake_targets/log/FlightTests/YYYY-MM-DD/`. Each `gnb-session-*` or
   `ue-session-*` directory contains `summary.txt`, `summary.json` and a
   `report/` directory with `gNBreport.html` or `nrUEreport.html`.
   You can copy either HTML file to a laptop and open it offline in Firefox.
   If you ran with `sudo`, you may need permission to read the files.
4. To see the radio events together, [combine the two HTML files in Firefox](#combine-the-two-html-reports-in-firefox).
   For the full data, keep the modem session folders and the separate core's
   `auxiliary-*` directory. Check `status.json` for missing logs or failed packet
   capture. Packet captures contain unredacted data.

### Combine the Two HTML Reports in Firefox

1. Copy **gNBreport.html** and **nrUEreport.html** from the same experiment
   to one computer. You only need these two files for the plots.
2. Open **gNBreport.html** in Firefox. Click **Import nrUE Report** and
   select **nrUEreport.html**, or drop the file on the import panel.
3. Check that the selected recordings belong to the same test. The browser
   rejects different run IDs and non-overlapping recording times. It keeps
   the time difference between the two launches, using recorded UTC for the
   initial alignment and each computer's monotonic clock for elapsed time.
   An interruption in NTP updates can reduce the accuracy of this comparison.
4. Click **Save Combined Report**. The downloaded **report.html** contains both
   sets of plots, gain-control actions and restart times. It works offline,
   including the UTC switch, zoom and curve selection. The browser processes
   both files locally.

The browser uses the points saved in each report. It cannot recover samples
omitted from a plot or read logs from a third computer. The local gNB report
already includes the core observations collected by `logx`. To include a
separate core, analyze raw events or use older reports without the import
button, [combine the full recordings](#combine-full-recordings).

## Quick Start and Flight Features

The [steps above](#run-a-flight-test-with-two-or-three-computers) use the
settings in the shipped profiles. For another launch directory, use absolute
`-O` and `--uecap_file` paths. OAI writes ordinary statistics in the launch
directory, so avoid launching from the configuration directory.

| Feature | Effect |
|---|---|
| `log` | RAN output, timestamped radio/protocol events and host observations. |
| `logx` | `log` plus local AMF, SMF and UPF logs by default. |
| `recovery` | Supervise and, when the documented recovery conditions require it, replace the OAI process. Requires logging. |
| `traffic` | Own the iperf3 server/client and record delivery. Requires logging and a UE peer address. |
| `pcap` | Logging plus bounded local packet capture with default settings. |
| `report` | Logging plus an automatically generated offline HTML report after shutdown. |
| `off` | Disable flight features; incompatible with other explicit flight features/collection options. |

Feature order does not matter: `--flight logx pcap` and `--flight pcap logx`
select the same collection. Every enabled flight run prints its summary at the
end and saves it; no separate summary command is needed. Top-level configuration
uses the same names, for example `flight = "logx pcap report recovery";`.
CLI values replace corresponding configuration settings. `--flight off` disables
an ordinary configured feature list; remove explicit core/packet options too
when disabling their collection. With no feature or collection option, logging
is off. Unknown feature names fail before starting the radio. AGC settings are
separate from the flight feature list.

The radio computers need no systemd unit or separate capture command. Each modem reads
these options before background processes, logging threads, or radio setup. It
starts the bundled Python collector, which owns the OAI worker and enables
the C recorder. Python 3 and the checkout's `tools/flight_test/` directory must
be present; no Python packages need to be installed. This is independent of
USRP model and service manager. Normal OAI platform requirements still apply.

In this guide, **native** means code running inside the C/C++ softmodem, as
distinct from the Python collector. It does not mean a USRP clock or hardware
timestamp. Numeric C recorder events carry source-host monotonic and UTC
timestamps; device ticks, where explicitly recorded and valid, are separate
fields.

Relative `-O` paths and relative files referenced inside the configuration keep
the same meaning because the worker retains the original launch directory.
Legacy OAI current-directory statistics therefore still use that directory.
Additional flight capture files use the directory below. The collector mirrors
redacted output to the terminal through a bounded asynchronous queue; a slow
terminal can lose console copies without blocking disk capture. The final
status records console loss separately.

Routine numeric detail defaults to `balanced`: the first eight observations per
thread/group are retained, followed by a deterministic 1-in-64 key selection for
ordinary TX transport, waveform mapping and healthy deadline detail. Related
mapper energy/quality records share one decision. PRACH mappings, failed sends,
missed/invalid deadlines, queue depth above one, gain changes, timing-advance changes
and recovery transitions remain selected. This reduces producer clock reads,
ring traffic, formatting and storage without changing radio calculations.

Repeated UE power calculations are also reduced in balanced mode. Each producer
tracks a fixed per-channel transition signature: selected power and generator
reference, MAC pathloss/TPC context, or relative correction/bounds/selected power.
Changes remain selected; unchanged opportunities retain sampled examples.
The relative translation and selected-bounds records share one decision. A
request repeatedly clipped to the same bound does not force every record.
PRACH remains fully selected. Intermediate steady raw requests are intentionally
unavailable, so use full detail when investigating their exact per-slot sequence.

For a focused diagnostic run, `--flight-recorder-detail full` (or top-level
`flight-recorder-detail = "full";`) selects every observation in these groups.
Other pre-existing periodic observations keep their existing cadence. No extra
option is required for normal logging. The native API also accepts
`OAI_FLIGHT_RECORDER_DETAIL=balanced|full` when used without the capture launcher.

The recorder batches disk writes and fairly drains the producer rings. Each
1024-record ring reserves 128 entries from routine records for critical detail.
This is preferential retention, not a guarantee against loss under sustained
overload. `sampling_health` counts intentionally reduced observation groups;
`event_loss`, `ring_health` and the aggregate footer report actual losses. A
complete footer with nonzero losses means an orderly but incomplete event trace.
The saved final summary makes that distinction explicit.

## Automatic UDP traffic

The n28 flight profiles already start an iperf3 server on the gNB and a client
on the nrUE. To supply your own traffic, remove `traffic` from the `flight`
list on **both** computers. You can leave the `flight-traffic-*` settings in
place. The collector ignores them when automatic traffic is disabled.

To enable traffic in another configuration, add `traffic` to both lists.
For example, the gNB can start logging, recovery and traffic with these settings.

```conf
flight = "log recovery traffic";
# Optional: use a specific existing local address instead of all addresses.
# flight-traffic-bind = "192.0.2.10";
```

For the UE, select the actual gNB-host address reachable through its PDU path:

```conf
flight = "log recovery traffic";
flight-traffic-peer = "192.0.2.10";
flight-traffic-direction = "both";
```

`192.0.2.10` is a documentation placeholder. Existing core routing and firewall
rules must already allow that path. The supervisor changes no routes or firewall
rules. The same keys can be supplied as `--flight-traffic-peer`,
`--flight-traffic-bind`, `--flight-traffic-port`, `--flight-traffic-direction`,
and `--flight-traffic-rate`. CLI values replace corresponding config values.
`--flight log traffic` enables traffic without automatic radio recovery.

The UE requires an explicit peer IP. Port defaults to 5201; direction defaults
to `ul`, with `dl` and simultaneous `both` available. Rate defaults to 1100000
bits/s **per direction**. Set `--flight-traffic-rate 500K`, `1.1M`, or `2M` on
the UE command to offer 500 kbit/s, 1.1 Mbit/s, or 2 Mbit/s respectively. Explicit
`Kbps`, `Mbps`, `Gbps` and integer bit/s are also accepted; K/M/G mean decimal
1000/1000000/1000000000, not bytes or binary multiples. For example:

```sh
sudo ./nr-uesoftmodem -O ue.conf --flight log recovery traffic \
  --flight-traffic-peer 192.0.2.10 --flight-traffic-direction both --flight-traffic-rate 2M
```

This offers **2 Mbit/s UL and 2 Mbit/s DL**. The UE iperf client selects the rate
also for DL-only/reverse traffic; the gNB server does not need a rate flag. In a
configuration file, use `flight-traffic-rate = "2M";`. The CLI overrides it.
The numeric rate in bit/s is recorded in metadata and the iperf command. These
are offered rates; actual received throughput and loss are reported separately.

UDP datagrams are 1200 bytes, reporting is once per
second, and healthy traffic runs continuously in one generation (`iperf3 --time 0`)
until the worker stops. Each generation binds both iperf3's
TCP control connection and UDP socket to the current `flight-interface` IP
and device (`SO_BINDTODEVICE`). There is no fallback to the management route.
An absent tunnel waits; an address change stops the old generation before
starting another. Failed generations retry after five seconds. A client with no
traffic process can resume a pending retry when fresh native evidence reports
a configured or resumed DRB after PDU acceptance. The same transition can wake
one connection failure within the next five seconds, with at least one second
between launches. Repeated readiness reports do not bypass subsequent backoff,
and this hint neither stops active traffic nor proves end-to-end delivery.
A client with no interval report for ten seconds is stopped, bounding stuck setup or reporting.
Receiving endpoints use a five-second receive timeout; the server also uses
iperf3's ten-second idle timeout to recover an idle control session.
Both endpoints request a five-second TCP outstanding-data timeout. This bounds
unacknowledged control traffic, not an idle control connection: a silent UL UDP
partition can leave the sender running, with delivery evidence unavailable.

Traffic children run at the inherited ordinary collector priority, in owned
process groups. Worker replacement, SIGINT and SIGTERM stop them; after one
second of grace a remaining traffic group is killed. Uncertain cleanup prevents
further traffic launches and automatic worker replacement. A peer outage or
traffic failure never requests radio recovery. Missing iperf3, unsupported
required options and invalid enabled settings fail before launching the radio;
no packages are installed. Runtime failures, including route, bind and peer
errors, remain explicit traffic evidence. A gNB server startup error stops
before radio launch.

`traffic.*.log` holds JSON Lines with generation identifiers, address changes,
gaps, bounded raw stdout/stderr (including partial/error output), parsed interval
fields, exit status and cleanup results. Typed reports identify UL/DL,
sender/receiver, endpoint and bidirectional stream tags, and preserve jitter,
lost/total datagrams and loss percentage when iperf3 supplies them. Final summaries
and retrieved server output are marked separately; they must not be added to
live intervals as extra delivered bytes. The UE requests server output so a
completed test can preserve both endpoint reports; the gNB independently
records its own intervals. Interrupted TCP control can prevent retrieval of a
receiver report. An absent receiver report means unavailable delivery evidence.
An interrupted remote `0/0` receiver summary is marked unavailable rather than
being interpreted as measured zero delivery.
Readable `[TRAFFIC]` lines in `stdout.*.log` and its optional console mirror show
at most about one live report per second per direction. Sender lines explicitly
show unavailable delivery; receiver lines show observed receive rate, jitter and
datagram loss. During continuous UL, inspect gNB receiver lines; the UE has only
its local sender intervals until remote reports are retrieved at completion.
Traffic JSON capture shares the host byte budget and free-space reserve; readable
lines share the stdout budget. Inspect writer losses and raw reports before
interpreting measured throughput.

`[FLIGHT OBSERVED]` lines in the same stdout logs show UE sync/PDU counter
increases and explicit DRB ready/lost/restored observations, plus per-device
TX/RX counter deltas at the existing radio-health interval cadence. Each line names
the worker PID and monotonic receipt time elapsed from attempt start, not exact
protocol time. Ready requires observed PDU acceptance and an active DRB; missing
fields do not imply loss, and bearer state does not prove delivery. Radio lines
show known positive deltas (time/sequence errors, underflows, short calls/exceptions,
RX overflow/gaps or queue discards) or explicit counter resets. Missing-only
intervals stay quiet. A short receive can be valid; counters alone do not prove
failure or delivery, and resets/unavailable deltas are distinct from zero.
These collector-generated lines share the stdout budget and optional
console mirror, with no new native producer logging.
Requested teardown observations carry `phase=requested_shutdown`; an inactive
bearer then describes teardown rather than a spontaneous recovery failure.

At shutdown, `[FLIGHT SUMMARY]` lines in the saved `stdout.*.log` summarize the
attempt's receiver evidence, registration and reacquisition observations, and
recording completeness. Each attempt also has `summary.txt` and `summary.json`;
the recovery session has corresponding totals over all attempts, including those
older than its bounded recent-attempt list. These summaries are collector-generated,
not modem-originated records. They exclude sender-only reports and duplicate final
iperf totals from received-byte accounting. A gap in reports is described as an
observation gap, not asserted to be an RF outage. Read the gNB summary for continuous
UL receiver evidence and the UE summary for continuous DL receiver evidence.

## Core Logs and Packet Capture

`--flight logx` automatically follows the local containers `oai-amf`, `oai-smf`
and `oai-upf`. `--flight log` retains RAN-only logging. To select only AMF,
use `--flight log --flight-core-logs amf`; this does not also collect SMF/UPF.
These source lists are equivalent:

```sh
--flight-core-logs amf smf upf
--flight-core-logs amf,smf,upf
--flight-core-logs docker:oai-amf,docker:oai-smf,docker:oai-upf
```

An explicit list replaces the default list, including with `logx`. Use
`docker:ACTUAL_NAME` for differently named containers or `journal:UNIT` for a
local systemd journal. In a `.conf` file use a string, such as
`flight-core-logs = "amf smf upf";`. Providing any `flight-core-*` option
also requests core collection; omitted sources use the three defaults.
`flight-core-ip` observes a remote endpoint but cannot grant access to its logs.

Collection uses local permissions. It never starts, restarts or reconfigures
a core component. For a core on another computer, follow
[Using a Separate Core Host](#using-a-separate-core-host). The gNB cannot
read remote Docker logs with `logx`. Missing containers, tools or access
appear as unavailable in the capture status. The radio can continue running.
AMF, SMF and UPF events help distinguish radio recovery failures from problems
establishing a session or forwarding data.

### Automatic Packet Capture

Add `pcap`, for example `--flight logx pcap report`. Any explicit
`flight-pcap-*` option also enables packet capture and uses defaults for the
remaining settings. Feature order is irrelevant. The default profile captures
on `any` (all local interfaces), with complete packets up to 262144 bytes and
a filter for N2 (SCTP 38412), GTP-U (UDP 2152), PFCP (UDP 8805), core
HTTP/HTTP2 (TCP 80/8080), DNS (53), iperf (5201 and an explicitly selected
traffic port), ICMP/ICMPv6 and ARP. This was selected after a live gNB/core/UE
capture; arbitrary application ports and custom core service ports need a
custom filter. The `all` profile removes
the protocol restriction:

```sh
--flight pcap --flight-pcap-profile all
```

`all` also includes radio sample-stream traffic and unrelated host traffic; it
can fill the byte quota quickly. For a selected interface/filter, use:

```sh
--flight log --flight-pcap-interface oai-cn5g \
  --flight-pcap-filter 'sctp port 38412 or udp port 2152 or udp port 8805'
```

An explicit filter overrides the profile filter. This captures Linux network
packets; it does not enable OAI T-tracer or reconstruct RACH messages from N2/N3.
Timestamped radio/protocol events provide RACH evidence. Capturing on `any` can
observe the same packet on a bridge and a virtual interface; do not sum these
copies as delivered traffic. Use the receiver reports for application delivery.

The default byte quota is 512 MiB across eight sequential files, with a maximum
capture duration of 3600 seconds. The capture **stops** at a quota; it does not
overwrite earlier files. Increase `--flight-pcap-max-bytes` or
`--flight-pcap-duration` for a longer/full capture. `--flight-pcap-files` and
`--flight-pcap-snaplen` remain available. Packet/block boundaries and final
statistics can exceed the nominal byte threshold, which the final status reports.
The flight free-space reserve also applies to capture and report generation.
Report generation checks remaining space periodically and before writing the
final HTML; this is a best-effort reserve, not an atomic filesystem quota. Missing packet/drop statistics are
unavailable, never silently reported as zero.

Core text is redacted and has a 64 MiB budget per session. Original source
timestamps and host receipt timestamps are retained separately, together with
container/image identity and start/end state. Collection does not read container
environments or authentication configuration. Intermediate restarts can remain
unobserved. Packet payloads are **not redacted**; packet directories are private
(0700), and files are 0600. Inspect sensitivity before sharing packet files.
The session's `auxiliary/` directory contains the core logs and packet files.
The collectors keep running when the modem restarts, including the wait
between attempts. Each quota and the packet capture duration cover the whole
session. The final session `status.json` records the collectors' outcomes.
Shutdown finalizes packet files before stopping the remaining owned processes.

## PRACH waveform preparation and experimental gNB detection

The UE prepares contiguous PRACH root and waveform tables on its existing RRC
task. No extra command-line option is required. Event 91 records whether each
transmission actually used a prepared waveform; event 88 still records the
complete transmitted span, and flight TX scaling applies to both prepared and
fallback waveforms. Preparation removes waveform construction from the TX path
when the table is ready. It does not correct transport delays, clock errors or
every source of missed deadlines.

The gNB keeps its existing detector by default. To test an alternative that
does not accumulate rejected correlation peaks into the detection reference:

```sh
sudo cmake_targets/ran_build/build/nr-softmodem -O targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.n28.25prb.x310.flight.conf --flight log recovery --prach-normalized-detection
```

Or add the top-level setting `prach-normalized-detection = 1;` to the config.
This experimental criterion compares the winning linear correlation peak with
the full IFFT's mean energy for the same root and occasion. For configured
`prach_dtx_threshold = 150;`, acceptance requires
`peak * bins > total * 10^(150/100)`. The threshold remains numerically 15 dB,
but its statistical meaning differs from the legacy peak-versus-running-reference
margin. The reference includes signal and noise; this ratio is not calibrated
RF SNR. Root products use symmetric nearest rounding to avoid a low-level DC
bias, and the peak must reach the receiver's existing first representable
normalized power unit (`bins * antennas`). Zero or sub-resolution input cannot
pass through a large ratio alone. Existing noise-readiness and indication-space
gates, PRACH configuration and TA conversion remain active.

With flight logging, events 100-105 preserve exact linear peak/total values,
the reference and gate selection, and separate long-preamble repetitions.
The repetition snapshots support local SISO RU formats 0-3 and share the existing
PRACH job allocation and lifetime. They add 13,424 bytes per captured occasion
and only the winning root is additionally correlated for each repetition.
Other paths explicitly report unavailable snapshots. The existing coherent
combining algorithm is unchanged. Check phase cancellation, coherent integer
wraps, sample-window validity, recorder losses and TX timing together before
attributing a rejection to the detector. Omit the new option for a legacy
control run; linear and repetition logging remain available in that run.

This is an experimental flight-branch correction, qualified with production
correlation code and synthetic signal/no-signal controls. A fresh physical RF
test is required to establish attachment and performance on that setup.

## Automatic UE recovery

The opt-in session supervisor uses the same executable, with no separate
service or operator command. This is experimental flight recovery; hardware
validation results and remaining limitations belong to the campaign report.
Enable it with:

```conf
flight = "log recovery";
```

```sh
sudo cmake_targets/ran_build/build/nr-uesoftmodem -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.flight.conf
# Or override the feature list on the command line:
sudo cmake_targets/ran_build/build/nr-uesoftmodem -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.flight.conf --flight log recovery
```

The session supervisor keeps one worker at a time. Normal OAI cell search and RRC
recovery run first. A missing IP address after 30 seconds does not cause a
restart. The following defaults are flight experiment policy, not 3GPP timers:

| Condition | Action |
| --- | --- |
| Cell search continues with actual RX progress | Continue searching, without a 30-second deadline. |
| Fresh native monitor snapshots but RX samples stop increasing for 10 seconds, confirmed for another second | Request a worker restart. |
| PHY slot submissions keep advancing but DL or TX completions remain frozen for the stall interval, confirmed for another second | Request a worker restart. |
| A cell was acquired, or established protocol context was lost, and 120 seconds pass without PDU acceptance or restoration of an earlier accepted session’s DRB context | Confirm on a later fresh observation at least one second after expiry is first noticed, then request a worker restart if the context is still absent and no protocol hold applies. |
| Unexpected nonzero exit or signal after native monitoring started | Retry with 5, 15, 30, then at most 60 seconds of process backoff. |
| An accepted or restored DRB context and RX/slot/DL/TX progress remain continuously observed for 60 seconds | Reset process-backoff escalation. This does not clear a network wait or prove video delivery. |
| Exit zero following a supported registration rejection | Retry after the recorded protocol and process waits. |
| Authentication/permanent rejection, malformed or unsupported restriction, unclassified exit zero, or failure before native monitoring starts | Stop automatic retries; retain the reason. |
| Ctrl+C or SIGTERM to the launched command | Stop the session, including during backoff; never relaunch. |
| Missing ping, tunnel, traffic, text logs or native telemetry alone | Record the observation; do not infer a stuck radio. |

Change the two experiment thresholds using optional config strings
`flight-recovery-stall = "10";` and `flight-recovery-attempt = "120";`, or the
matching `--flight-recovery-stall` / `--flight-recovery-attempt` CLI options.
Both values must be finite and at least one second. For example:

```sh
sudo ./nr-uesoftmodem -O ue.conf --flight log recovery \
  --flight-recovery-stall 10 --flight-recovery-attempt 120
```

The stall threshold concerns local RX/DL/TX processing that stops progressing,
with fresh monitor evidence and the confirmation step above. It is not a
link-loss timeout or an iperf3 timeout. The attempt threshold starts after a cell
is found, or after established protocol context is lost, and waits for PDU
acceptance or the accepted session's DRB context to return. When the UE goes
back to searching for a cell, the timer stops. The next successful synchronization
starts a fresh attempt. An idle, established connection has no such deadline.

At attempt expiry, repeated policy ticks over the same sample cannot confirm a
failure. A later fresh source observation, received at least one second after
the first expiry check, must still show missing context. Restoration cancels
the pending restart; missing telemetry or an active protocol hold clears the
pending expiry confirmation. Network barring and backoff remain authoritative.
A requested worker shutdown gets ten seconds of grace, then its owned process
group is killed and fenced before replacement.

The implemented registration-reject subset preserves decoded T3346 lower
bounds and T3502 values across worker attempts, uses a ten-second short-retry
lower bound, and applies the long wait after five eligible failures (immediately
for causes 95, 96, 97, 99 and 111). Cause 101 is included because it was observed
on this bench. Other causes and unknown optional IEs inhibit automatic retries.
This is a conservative fallback around OAI's existing terminal rejection path,
not a complete implementation of [TS 24.501 registration procedures](https://www.etsi.org/deliver/etsi_ts/124500_124599/124501/18.07.00_60/ts_124501v180700p.pdf).
Network selection, forbidden-area lists, all NAS timers and in-process retry
state/context ownership still belong in the native NAS/RRC implementation.

Each session retains numbered attempt directories, native progress, rejection
decisions, planned/actual launch times, backoff deadlines, signal/exit
classification and process-group cleanup outcomes. Eligible retries have no
lifetime attempt limit. The session status keeps only the latest 32 attempt
summaries plus total/omitted counts; individual attempt logs retain the history
subject to storage limits. Cleanup uncertainty stops replacement rather than
starting a second possible radio owner. Native snapshots use a private inherited socket and a normal-priority
C monitor thread independent of the recorder writer. Producers update bounded
lock-free counters. Sampling and socket delivery are best effort: missing data
is explicit and cannot prove the absence of a network restriction. Restrictions
persist within this supervisor session, not across a reboot or a newly launched
command. PDU acceptance is control-plane evidence; inspect traffic/application
measurements before calling an attempt successful. A resumed/configured DRB following an
earlier PDU acceptance cancels the acquisition deadline without claiming application
delivery. RRC_CONNECTED or fresh PHY samples alone do not cancel it. The native
DRB observation clears when the context is released, suspended, or reset.

## gNB recovery and radio-health evidence

The same `flight = "log recovery";` setting enables a gNB session supervisor. It does not use UE attach, TUN,
IP-address, PDU-session, NAS, DRB, or cell-acquisition deadlines. A gNB may retry an unexpected nonzero
worker exit, or an explicitly requested radio-failure restart, after **two fresh, ordered, active snapshots for one device slot** show an increase in either
`tx_send_accepted_samples` or `rx_returned_samples`. The first static snapshot, requested TX samples, counters
from different slots, stale/reordered snapshots, startup failures, and clean unclassified exits do not
qualify. The same capped 5/15/30/60-second process backoff and ten-second owned-group fencing apply. Ctrl+C
and SIGTERM stop the whole session and never relaunch it. A gNB startup or replacement attempt that exits
before this qualification stops conservatively. After 60 seconds of uninterrupted
radio progress on one device without a local TX fault, the next retry again waits
five seconds.

Each worker also records private monitor-socket `radio_health` schema-v1 datagrams in `radio_health.*.log`
JSON Lines. The stream retains accepted raw snapshots and per-device intervals, including source/collector
gaps, active/closed lifecycle, supported-but-unobserved values, value decreases or counter resets, and
first/last native event identity. It marks every late, underflow, overflow, queue, missing, or in-flight
finding with `candidate_action="observe"` and `qualified=false`. Those records are evidence for offline
analysis only. The separate recovery policy evaluates the following sustained combinations and records its
decisions in `recovery.*.log`; a raw diagnostic record alone is never a restart command.

With `recovery` enabled, both roles request a coordinated worker restart after the existing
`flight-recovery-stall` window (default ten seconds) continuously shows either:

- Ongoing TX submission and acceptance, RX progress, asynchronous polling and new local TX schedule errors
  in every interval. Full UHD acceptance does not erase evidence of subsequent schedule rejection.
- No accepted TX samples while a send remains in flight, or while the TX queue remains nonempty without
  dequeue progress. Idle UE acquisition is not treated as a stuck transmitter.

The intervals must be fresh, consecutive and from the same active device, with unchanged capabilities and
no monitor send losses. A gap, missing required metric, counter reset, device closure or healthy interval
clears the pending observation. Underflow counts alone never request a restart. The persistence window is
an engineering recovery policy, not a 3GPP limit or proof that every transmitted packet was lost.
This uses the existing owned-process shutdown, retry delays and network-restriction handling; it does not
retime samples or reset a live UHD stream. Logging without `recovery` remains observational.

Native event 112 records the TA command actually applied by PHY, its RAR/MAC-CE type, before/after sample
counts and samples per millisecond. Event 16 retains the MAC command-reception evidence. Event 113 records
requested/completed RX acquisition/tracking transitions; events 40/41 retain gain request, hardware
readback and validity. Event 114 identifies a TX barrier-capacity stop. Join these by process attempt and
monotonic time with sync epochs and TX schedule events, accounting for recorder loss. These additions do
not change timing-advance arithmetic, gain decisions or the uncalibrated TX operating point.

Event 126, `UE_TA_AGGREGATE_APPLIED`, adds the full signed aggregate internal TA
command: its value is the net adjustment plus 31. It also retains UE, frame/slot,
before/after sample counts and samples per millisecond. Event 112 keeps its
existing field meanings; do not reinterpret an older event as this aggregate.

Event 127, `GNB_UL_MAC_REJECT`, identifies a rejected uplink MAC PDU with its UE
RNTI, frame/slot, HARQ PID (or -1 when unavailable), PDU size and Msg3/MsgA versus
other reception path. Event 128, `PDCP_RX_STATE`, retains the PDCP UE ID, bearer
and role identity, received sequence number, RX_DELIV, RX_NEXT and cumulative
discarded-PDU count after a receive call. The PDCP UE ID is not necessarily the
radio RNTI, and an input rejected before header decoding can leave the previous
received sequence number. Neither event contains payloads or security keys.
MAC-rejection and PDCP-state records are sampled in balanced detail mode; a
forward PDCP receive gap forces observation. PDCP timer transitions between
receive calls are not a complete event history. See [EVENT_SCHEMA.md](EVENT_SCHEMA.md)
for field packing, units and sampling rules.

Schema v1 currently advertises bounded device slots and TX send, TX async, RX stream, and TX queue metrics.
The collector distinguishes known counters, known gauges, and bounded future numeric names that remain opaque
until documented. Requested TX, accepted TX, and delivered TX are separate facts; v1 has no delivered-sample
metric. A supported counter observed as zero differs from an absent gauge. Device ticks are not interpreted
unless their companion `*_device_time_valid` value is observed as one. The `*_sample_rate_microhz`
gauges preserve the actual nominal rate returned by the backend, rounded to the nearest microhertz
(divide by 1,000,000 for Hz). For example, `7680000005984` means `7680000.005984 Hz`.
The older `*_sample_rate_hz` gauges are additionally present when the nominal rate is exactly an integer
in Hz. These are backend-coerced nominal rates, not measurements of oscillator accuracy or requested
configuration rates. `tx_send_inflight` and `rx_recv_inflight` preserve
pending-call evidence only when the corresponding known accepted/returned sample delta is zero; unavailable
deltas remain unavailable rather than becoming zero. Native sample counts follow UHD send/recv return
semantics per channel for a stream; they are not RF-delivery proof. Event counts aggregate per registered
device/stream, and valid last metadata includes only the latest channel rather than a per-channel event
history.

The radio-health writer shares the existing `flight-host-budget` and free-space reserve with host and recovery
journals. It uses the same bounded sequential rotation; a quota or storage loss is retained in final status
and never blocks radio work.

## Output and optional settings

With no overrides, each invocation creates:

```text
<checkout>/cmake_targets/log/FlightTests/YYYY-MM-DD/
  ue-<UTC-start>-<pid>-<unique-id>/
    metadata.json
    stdout.0000.log
    stderr.0000.log
    host.0000.log
    radio_health.0000.log
    recorder/oai-flight-recorder-*.ndjson
    status.json
```

With recovery enabled, the parent directory instead contains a
`ue-session-<UTC-start>-<pid>-<unique-id>/` directory with its own
`metadata.json`, `status.json`, `recovery.*.log` journal and
`attempts/000001/`, `attempts/000002/`, etc. Each attempt contains the usual
capture files. Session/attempt identifiers join the failure to its replacement;
separate files preserve crashes and forced-stop evidence. Stream and recorder
quotas apply per attempt, and the disk free-space reserve still applies.

The gNB uses a `gnb-` prefix. `YYYY-MM-DD` is the host's local date at launch.
Event timestamps retain UTC epoch nanoseconds and monotonic nanoseconds;
changing directory naming does not synchronize clocks. Linked Git worktrees
use the main checkout's `cmake_targets/log/FlightTests` root when discoverable.
Separate invocations never reuse a run directory. Startup prints the actual
capture path. Directories are private (0700) and files are private (0600).

All settings below are optional, work for both roles, and can be supplied as
strings in the `.conf` file or as their matching CLI option:

| Config key / CLI option | Default | Purpose |
| --- | --- | --- |
| `flight-output` / `--flight-output` | date directory above | Explicit capture parent directory; relative to the launch directory if relative. |
| `flight-repo` / `--flight-repo` | discovered checkout | Relocated checkout containing the bundled collector and source metadata. |
| `flight-interface` / `--flight-interface` | `oaitun_ue1` | Optional interface observation. |
| `flight-core-ip` / `--flight-core-ip` | absent | Optional remote endpoint for host observations; not required to record OAI. |
| `flight-gpsd` / `--flight-gpsd` | absent | Optional GPSD `HOST:PORT` observations. |
| `flight-recorder-budget` / `--flight-recorder-budget` | `0` | Numeric recording byte cap; `0` means no total cap. Positive values: 8192..INT64_MAX. |
| `flight-stdout-budget` / `--flight-stdout-budget` | `0` | Combined stdout/stderr byte cap; `0` means no total cap. |
| `flight-host-budget` / `--flight-host-budget` | `0` | Host observations byte cap; `0` means no total cap. |
| `flight-min-free-bytes` / `--flight-min-free-bytes` | `536870912` (512 MiB) | Free-space reserve; `0` explicitly disables this guard. |
| `flight-run-id` / `--flight-run-id` | absent | Shared experiment label for gNB, UE and separate core capture; not a clock-alignment guarantee. |
| `flight-core-logs` / `--flight-core-logs` | AMF/SMF/UPF with `logx` or core options | Exact local sources; aliases `amf smf upf`, spaces or commas, also `docker:NAME` / `journal:UNIT`. |
| `flight-pcap-interface` / `--flight-pcap-interface` | `any` when capture enabled | Select a local interface; supplying it enables capture. |
| `flight-pcap-filter` / `--flight-pcap-filter` | default profile | Explicit BPF filter overrides the profile and enables capture. |
| `flight-pcap-profile` / `--flight-pcap-profile` | `default` | `default` connection/traffic protocols or `all` packets; enables capture. |
| `flight-pcap-max-bytes` / `--flight-pcap-max-bytes` | `536870912` (512 MiB) | Total nominal packet-file byte quota; boundary overhead is reported. |
| `flight-pcap-files` / `--flight-pcap-files` | `8` | Maximum sequential packet files; stop instead of overwriting. |
| `flight-pcap-snaplen` / `--flight-pcap-snaplen` | `262144` | Maximum captured bytes per packet. |
| `flight-pcap-duration` / `--flight-pcap-duration` | `3600` | Maximum packet-capture duration in seconds. |

For example, prepare different configuration files before the take-offs:

```conf
flight = "log";
# Optional overrides; omit these to use the defaults.
flight-output = "/data/FlightTests/takeoff1";
flight-min-free-bytes = "1073741824";
```

Or override only the directory on the terminal:

```sh
sudo cmake_targets/ran_build/build/nr-uesoftmodem -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.flight.conf --flight log --flight-output /data/FlightTests/takeoff1
```

The default retains successive files for the whole run while space is
available. Numeric files are at most 16 MiB, stdout/stderr files 8 MiB, and
host files 4 MiB. Older files are never overwritten. RAM rings and producer
sampling stay bounded independently of the amount stored on disk. The former
128 MiB maximum has been removed.

The free-space reserve is a configurable operational default, not a guarantee
of sufficient storage for a flight. Checks run in the asynchronous collectors
(once per second and on file rotation for the C recorder; cached for up to
0.5 seconds for text writers). Other processes can consume space concurrently;
this is not an exclusive filesystem reservation. Reaching a selected cap,
reserve, or write error reports incomplete capture and keeps OAI running.
Metadata/status remain separately limited to 512 KiB each. Retain and inspect
the final status and recorder footer when assessing completeness.

## What is collected

- Numeric source events for UE synchronization, AGC observations, measurements,
  random access, RRC, PDU establishment, and timing advance; gNB link/traffic,
  HARQ and random access; sampled USRP RX/TX results.
- Redacted stdout/stderr and bounded-buffer host/interface/clock observations.
- Optional selected core logs and packet capture when explicitly configured.
- Binary, configuration, source and adjacent runtime-plugin fingerprints.
- Private native radio-health snapshots, per-device metric intervals, lifecycle and observer-only transport diagnostics.
- Exit status, intentional signals, recording failures, and loss counters.
- CPU frequency/governor settings, bounded kernel throttle-counter deltas and optional Raspberry Pi firmware undervoltage flags, without tuning.

Startup metadata retains kernel/architecture, CPU count/affinity and collector
priority. When `uecap_file` is actually configured, startup checks that the XML
file is readable, nonempty, at most 1 MiB and syntactically valid before radio
launch. Its fingerprint is retained without XML contents. This preflight does
not validate ASN.1 semantics or compatibility with the selected RF settings;
native capability validation remains authoritative. An omitted capability
file preserves the native built-in path. No SIM credentials are added to this
manifest.

No core address or GPS daemon is required. Missing optional host facilities
are recorded as unavailable. Neither interface observations nor an ICMP result
prove application connectivity. Logging alone never restarts the worker.
Ctrl+C remains an operator stop and is delivered to the owned worker group as
SIGTERM, avoiding the gNB's partially initialized early SIGINT cleanup path.
The journal/status preserve the requested and delivered signals. SIGTERM uses
coordinated native shutdown once installed; during early startup its default
termination can leave a missing recorder footer. After the existing
10-second grace period, a stuck owned group is killed. Exit status is retained.

Raw configuration, environment, Git diff, camera video, application frame
counters and glass-to-glass latency are not collected. Packet bytes are captured
only through the explicit optional packet settings above. Console and core-text
redaction suppress recognized secret/SIM/authentication blocks, but cannot
classify every possible protocol dump: review private captures before export.
UHD TX asynchronous metadata is collected through the private radio-health
channel in `radio_health.*.log`. Use its supported typed counters, source sequence
and timestamps to distinguish startup, steady operation and teardown. Numeric
RADIO_TX events describe sample acceptance; they do not prove RF delivery.

## Summaries and the combined timeline

**Watchdog and Restart Times** shows consecutive modem launches within
each recovery session. A long pause can start well before the stop request.
For example, the UE can wait 120 seconds for its connection context and
then confirm the condition before asking the modem to stop. After SIGINT,
the supervisor normally allows 10 seconds for shutdown before trying
SIGKILL on the modem process group. This deadline cannot guarantee when
the operating system will finish terminating a process.

Stop to Start includes shutdown, cleanup, the remaining retry wait and launch.
The supervisor schedules successive retries after 5, 15, 30 and then 60 seconds.
An active network timer can delay a retry further. Cleanup can overlap that
wait, so the table counts only the part still left after cleanup. Exit to
Start also works when a modem exits on its own. Each interval uses one
host's monotonic clock. Older captures can lack individual timestamps.
Starting a new process does not establish that the UE is connected again.

`summary.py` supplies `AttemptTimeline` for the readable `[FLIGHT OBSERVED]`
lines and `SessionSummary` for attempt/session totals. Their times are Python
collector receipt observations on the host, including elapsed monotonic time;
they are not exact protocol transition times, first-packet times or USRP
timestamps. Numeric C recorder events separately carry source-host event times.

Keep three milestones distinct: PDU acceptance is control-plane evidence,
active/restored DRB is bearer-context evidence, and a positive local iperf3
receiver report is observed delivery for that interval. TUN presence, sender
rate or DRB state alone does not establish application delivery. Idle periods
and absent receiver reports are observation gaps, not automatically failures
or measured RF outages.

After a bearer loss, `recovery.csv` counts the first positive local receiver
interval reported after the UE has reported an active bearer again. A delayed
iperf3 report while the bearer is down cannot end the outage. The timestamp
records when the collector saw the report. It cannot identify the first
packet that reached the receiver.

Each attempt writes `summary.txt` and `summary.json`; recovery sessions also
retain totals across attempts. The summary reports recorder footer/loss state,
text-writer loss and available receiver evidence. An orderly footer can still
report lost events. Recreate the bounded offline summary from a closed attempt:

```sh
python3 tools/flight_test/summary.py /path/to/attempt
```

Its output states the 64 MiB scan budget and any truncation, malformed/partial
lines or unavailable files. Session parents keep their status and recovery
journal; this command takes an individual attempt.

The shipped profiles include `report`. After each modem stops, the collector
automatically creates `report/gNBreport.html` or `report/nrUEreport.html`.
For a combined view of these files, use [the Firefox import](#combine-the-two-html-reports-in-firefox).
The local report runs in a separate process with a 1 GiB virtual-memory
limit. A generation failure leaves the modem's exit status and original
recordings intact. Check `report_status.json` and regenerate on a computer
with adequate memory. Limiting the number of plotted points does not limit
the memory needed to decode the recordings.

### Combine Full Recordings

Use this method when you want the separate core logs in the same report,
need the full CSV and JSONL exports or have older captures. Run it once
after the experiment on a computer with the flight tools.

1. Copy the completed `gnb-session-*` and `ue-session-*` directories to
   one computer. In this example the copies are named `$HOME/takeoff1/gnb`
   and `$HOME/takeoff1/ue`. Each directory should contain its own
   `attempts/` directory. If you recorded a separate core, copy the
   **specific** `auxiliary-*` directory printed by `flight_auxiliary.py` as
   `$HOME/takeoff1/core`. Its `auxiliary-*.log` files must be directly inside.
2. From the repository root, run the command below. **Omit the `--core`
   line when the core ran on the gNB or you skipped the separate collector.**
   The report finds the gNB's local core logs automatically.

   ```sh
   python3 tools/flight_test/timeline.py \
     --gnb "$HOME/takeoff1/gnb" \
     --ue "$HOME/takeoff1/ue" \
     --core "$HOME/takeoff1/core" \
     --output "$HOME/takeoff1/report"
   ```

3. Open `$HOME/takeoff1/report/report.html`. The output directory must be
   new and its parent must exist. To put the combined report beside the
   existing local gNB report instead, use `--output "$HOME/takeoff1/gnb/report"`.
   This writes `report.html` and places the exports in `combined/`. Existing
   combined output is never overwritten.

The tool also accepts individual attempts and repeated `--gnb`, `--ue` and
`--core` arguments. It reads core text and metadata and leaves packet payloads
untouched. To rebuild just one role, supply only its input and choose a new
output directory. The resulting standalone file is named `report.html`.

Synchronize host clocks before recording when possible. For one separate
core with a measured, stable clock difference, pass `--core-clock-ahead-ms`
to `timeline.py`. For example, use `250` if the core was 250 ms ahead of
the radio hosts or `-250` if it was behind. This adjusts only the elapsed-time
plots for the one directory supplied with `--core`. Local packet captures
keep their host's clock. Show UTC and the event files retain the recorded times. A single
offset cannot correct clock drift or prove the timing of individual packets.

The output contains `events.csv`, `events.jsonl`, `recovery.csv`,
`clock_segments.csv`, `metadata.json`, per-attempt decoded source records under
`decoded/`, and a standalone `report.html`. The HTML groups plots by units and
offers host-UTC and per-domain elapsed-time views. Defaults limit plots to
2000 points per series and 128 series; `--max-plot-points` and
`--max-plot-series` change these display limits. CSV/JSON Lines exports retain
all selected normalized records, including fields and source-file/line
references. Recorder sampling, losses and malformed input still limit what was
available to normalize.
Distinct families are represented before repeated entities; event families take
precedence within the same rank, after the existing MCS reservation. When the
series limit omits entire families, `omitted_families.csv` identifies each one
with its available counts. A BLER direction excluded by the limit is labelled
as undisplayed rather than absent from the source.

Connection and Radio Events appears first and contains radio/protocol events.
Recovery and Automatic Gain-Control Actions is the final plot, with yellow AGC
row titles. It includes recorded recovery-policy decisions, observed supervisor
state changes, worker/backoff/cleanup lifecycle,
RX AGC proposals or submitted requests, gain-device results, and digital TX
scaling results. Periodic progress snapshots and RX hold observations do not become
action rows. Inspect a point for reasons, attempt/generation, requested gain,
valid readbacks and error status. A decision/request does not prove actuation;
digital TX scaling does not establish hardware RF gain or transmitted RF power.
Gain results without a proven request-metadata join retain their direct status
and valid readbacks, with an explicit missing-metadata label.
New recovery journals separately record stop-request outcomes: signal sent,
observation only, worker already exited, or signalling failed. Older journals
without this record do not establish an exact signal time or prove no stop occurred.
Each plot has independent Hide All/Show All controls and expandable row help.

Ordering uses host monotonic clock domains. A proven host boot can share a
domain; unknown boot identity keeps attempts or core captures separate. The
report detects changes in wall-minus-monotonic offset above
`--clock-step-ms` (default 5 ms) and splits clock segments. A detected step is an
observed offset change, not an estimate of oscillator accuracy. The elapsed axis
keeps the first UTC/monotonic anchor to preserve monotonic continuity. Detected
steps are disclosed; later cross-host alignment is still unverified. Recovery
durations are collector-observed milestones within one attempt, proven boot
and clock segment; the report does not bridge an uncertain clock boundary.

Host UTC alignment across machines remains **unverified**, even when labels
match or chrony observations are present. Cross-host timing uncertainty is
unavailable, not zero. Core source timestamps stay in their original fields;
the plotted core time is collector receipt time. Experiment/run, session,
attempt, host/boot, source ring/sequence and available RNTI/frame/slot or sync
identities support inspection without inventing associations. SFN wraps every
10.24 seconds; it cannot by itself join captures. The report does not infer
one-way latency, exact cross-host RACH pairing or USRP timing from these clocks.

## Gain observations

Gain control is selected separately from flight capture. `agc` is not a valid
`flight` token. For an initial fixed-gain comparison on either NR role:

```conf
agc-mode = "observe";
agc-directions = "rx";
flight = "log recovery";
```

On the UE, omit the old `agc = 1`/`--agc` acquisition option in observe mode;
the resolver rejects that conflict. The current managed-radio integration uses
one radio, one RX stream and one TX stream, with an optional backend capability
interface. Unsupported combinations report an error instead of silently using a
second gain writer. The legacy no-option/off radio path remains available.
UE managed modes, including `--agc` alone or `agc = 1`, default to the existing
software CFO compensation `cont-fo-comp = 1` when that option is absent. Startup
logs this resolved default. Explicit modes 1/2/3 are preserved; explicit mode 0
is rejected. Thus the legacy gain-acquisition policy remains selectable, but its
former default hardware-CFO-retuning path is replaced by software compensation.
Use the same explicit CFO mode when comparing gain policies. Hardware CFO retuning after TX
admission has no qualified quiescent boundary and is rejected before streaming.

`continuous` with explicit `agc-directions = "rx"` enables the new RX controller.
On the UE, adding `agc = 1` selects legacy acquisition followed by new tracking;
without it, acquisition and tracking use the new policy. A loss of synchronization
returns to the selected acquisition policy. On the gNB, the controller starts in
listening/tracking mode. Before a fresh qualified PUSCH reference is available,
a sparse raw-sample policy can raise RX gain toward a modest converter-resolution
floor: sqrt(2)/0.03 converter codes RMS (about -32.8 dBFS for full scale2048).
It holds above that floor, rejects all-zero observations and retains the normal
peak, settling, step and cooldown guards. It is an engineering acquisition aid,
not a noise/SNR estimator or a guarantee that a weak PRACH will be detectable.
A fresh PUSCH reference takes precedence; this raw policy never targets the
higher connected-mode reference level merely because no UE is present.
The controller is opt-in. Device/band/configuration qualification does not carry over to another radio merely because its model matches.


`observe` records hypothetical one-step RX decisions without applying them.
Raw-read observations provide sparse component peak and near-rail counts;
serving SSB or detected PUSCH provides the tracking reference. The reported
reference level is a full-grid-equivalent digital level, not the power averaged
over idle slots and not calibrated RF input power. A sparse observation does not
establish that every sample avoided clipping.

The decoder writes `radio_gain.csv`, `radio_rx_level.csv` and
`radio_rx_decisions.csv`. Decisions retain their actual input gain, generation,
sample-range endpoint, reason and proposed gain; `submitted` distinguishes a
real admitted request from an observe-only proposal. A backend result includes
reported gain and a device-time bracket when available. `agc-rx-settle-us`
defaults to 20000 and excludes transition samples from gain-dependent reports;
it is an engineering guard, not a guaranteed analog settling-time calibration.

The new UE RX policy permits positive gain steps after the shorter of that
settling guard and the normal 200 ms cooldown. Each step still requires a fresh,
settled observation from the current gain generation, retained peak headroom,
and admission by the single gain owner; it remains bounded to 3 dB. This applies
to new-policy acquisition and tracking, including reacquisition. It avoids waiting
for the full 200 ms cooldown between increases when a weak signal needs several steps.
It does not promise a gain change every 20 ms: sample availability, device
completion and the other guards also determine when a request is possible.
Downward changes and gNB decisions retain the 200 ms cooldown, and legacy UE
acquisition is unchanged. These intervals are implementation policy, not 3GPP
requirements or a guarantee of successful attachment.

TX request records in `ue_tx_power.csv` describe the MAC request and generator
reference for PRACH/PUSCH/PUCCH/SRS. `gnb_tx_reference.csv` describes configured
SSB reference power and generator amplitude. Neither file reports measured RF
output. They are the established absolute-mode records and retain their existing
meaning. Explicitly requesting managed TX never silently enables RX-only control.

Use `agc-mode` independently from `flight = "log recovery"`; `flight` has no
`agc` token. On the UE, `--agc` selects the retained legacy acquisition policy.
Adding it to `continuous` selects legacy acquisition followed by new RX tracking;
it does not add a second hardware gain writer. On the gNB, legacy `--agc` and
`acquisition` are unsupported. `observe` computes decisions without changing
samples or gains and does not support combining legacy acquisition with it.

Managed TX holds analog gain fixed after initialization. The UE applies the
MAC's requested power to each complete active PRACH, PUSCH/Msg3, PUCCH or SRS
waveform span, including cyclic prefixes. The initial supported layout is one
TX stream, normal CP and symbol-disjoint channels. Overlapping channel spans
are rejected rather than scaled with one slot-wide multiplier. PUSCH TPC is
applied in scheduled transmission order, and a queued grant is rejected if its
BWP/power configuration changed before that transmission.

### Managed TX power modes

`tx-power-mode` selects the managed-TX mapping. It is `"absolute"` when absent,
which is the existing profile-backed behavior. `"relative"` is available only
with `agc-mode = "continuous"` or `"observe"` and
`agc-directions = "tx"` or `"both"`; the resolver rejects a selector in
acquisition/off or RX-only operation. `observe` keeps its existing non-actuating
behavior: it can calculate and record the selected mapping but does not change
samples or gain.

For a relative run, select the mode without an `agc-tx-profile`:

```conf
agc-mode = "continuous";
agc-directions = "tx";
tx-power-mode = "relative";
flight = "log recovery";
```

`flight = "log recovery"` remains independent capture and supervisor selection;
it neither selects a TX mode nor turns a relative-occasion erasure into worker
recovery. Supplying `agc-tx-profile` together with relative mode is a
configuration error. Conversely, absolute managed TX continues to use the
qualified profile path described below.

Relative mode is a calibration-free digital RMS envelope. The backend-reported
analog TX gain is fixed at attachment; it is a device setting, not a power
calibration. The native reference has nominal value 23. With `AMP = 512` and
component full scale 2048, its digital reference is -12.041 dBFS. The default
6 dB engineering backoff yields native bounds `-3..17`; the lower bound follows
the fixed-point quantization quality/EVM limits. The emitted configuration
record is authoritative if the component full scale changes these bounds.

For an actuating UE, the first usable PRACH request is bounded by standard
`Pcmin`, `Pcmax` and network `p-Max` before it initializes a nonnegative
translation: `offset = max(0, native_min - first_nominal)`. MAC then intersects
the standard channel range with `native_bounds - offset`, and the digital
mapper receives `selected_nominal + offset`. A first nominal request of -26
therefore gives offset 23 and bounds `-26..-6`; requests from -26 through -8
retain their 18 dB progression. Event 68 records the serving PCI, first request,
offset and translated bounds. Idle writes cannot initialize this reference.

The translation is shared by PRACH, Msg3/PUSCH, PUCCH and SRS and stays fixed
through retries and reconnects within the same radio attachment. RA preparation
may proceed before initialization; active channel selection requires the
reference. A different serving PCI or a retune after initialization requires
a restart. A request below the translated floor can still saturate there.
TPC and PHR use the same effective limits. PHR compares the effective ceiling
with the unclamped requested nominal power, retaining a deficit when saturated.
A network `p-Max` can lower the selection ceiling but cannot change the offset.
These nominal coordinates and the encoded effective Pcmax are not verified RF
dBm; the translation supplies relative digital progression without calibration.

PRACH additionally retains a procedure-local starting point in relative mode.
If its first raw protocol request is below the available digital floor, repeated
retry increments must not all disappear into that floor. Each subsequent PRACH
therefore selects `first_selected + (current_raw_request - first_raw_request)`,
bounded by the live effective limits. This preserves protocol ramp and measured
pathloss changes without treating an uncalibrated absolute request as RF power.
The correction `first_selected - first_raw_request` also shifts the open-loop
base of Msg3/PUSCH, PUCCH and SRS, before their ramp-headroom and TPC limit
decisions. It is separate from the accumulated TPC state and is applied once,
including when SRS shares the PUSCH adjustment state. For example, PRACH raw
`-87` selecting `-40` establishes a correction of `+47`. A subsequent PUSCH raw
request of `-77` then requests `-30`, instead of falling back to the `-40` floor.
PHR uses this translated, unclamped demand and the same effective ceiling.

The procedure-local starting point survives successful RA and ordinary power
configuration updates. It resets at RA initialization/reset; relative UL power
selection is unavailable until PRACH establishes the next reference. Publishing
a new reference advances the existing deferred-PUSCH configuration generation,
so a queued older grant cannot be reinterpreted under the new reference. This
does not move the radio attachment's fixed translation or change hardware gain.
Events 107/108 expose PRACH inputs and saturation; event 115 records the raw
channel request, correction, translated request and live bounds.
This is an experimental relative-power policy; the calibrated absolute mode is
unchanged and physical attachment/false-detection qualification remains required.

At the gNB, one common generator amplitude receives the fixed 6 dB
backoff. Allocation changes preserve channel-relative amplitudes; there is no
per-slot occupancy normalization.

Relative preflight checks the complete active waveform before it writes samples.
An unusual crest/peak or fixed-point quality failure zeros the complete active
occasion, emits the relative erasure evidence, and leaves later TX occasions
eligible. The zero buffer still advances device time. Treat that erased occasion
as an RF-gate failure, not evidence of an emitted waveform. Missing references,
unsupported channel/span/overlap structure, and other admission faults remain
fatal managed-TX failures. Relative records provide digital dBFS and sample
evidence only: they establish neither RF dBm, conformance, nor a universal
crest-factor guarantee.

The gNB chooses one common generator amplitude from configured SSS resource-element
power in absolute mode. It preserves channel-relative amplitudes as allocation
changes; it does not renormalize every slot to equal total power. Composite
symbol power and converter peaks are checked before submission. Neither role
increases TX power simply because its RX gain controller sees a weak signal.

### Absolute TX profiles

The `agc-tx-profile` config section applies to absolute mode and identifies one
connector and operating point:

| Field | Meaning |
|---|---|
| `id`, `provenance` | Profile identifier and qualification evidence reference |
| `device`, `antenna` | Exact backend connector identity and port readback |
| `qualified` | Explicit operator qualification; defaults to false |
| `minimum-frequency-hz`, `maximum-frequency-hz` | Qualified frequency interval |
| `sample-rate-hz`, `bandwidth-hz`, `reported-gain-db` | Actual sample rate, analog filter bandwidth and fixed TX gain |
| `component-full-scale` | OAI sample magnitude before the backend converter |
| `reference-dbm` | Connector power at unit complex RMS/full scale |
| `minimum-dbm`, `maximum-dbm`, `uncertainty-db` | Qualified active-channel output range and its uncertainty |
| `peak-limit-fs` | Maximum component peak/full scale; default 0.7 |
| `quantization-tolerance-db` | Maximum digital rounding power error; default 0.5 dB, maximum 1 dB |
| `quantization-evm-limit` | Maximum additional digital rounding EVM; default and maximum 0.03 |

A profile is not inferred from an uncalibrated gain setting. In absolute mode,
missing qualification or a connector/rate/filter/gain/converter mismatch rejects
explicit managed TX. An explicitly supplied UE network `p-Max` must fit the
same physical output range; unsupported alternate limits are rejected. An
infeasible request is not silently clipped while MAC reports unchanged
power/headroom. An absolute-mode runtime mapping, headroom or profile failure
closes managed TX admission and asks the existing ITTI shutdown path to stop the
worker. This is a configuration/actuation fault, not a new radio-recovery
threshold.

`radio_tx_power.csv` joins each channel request to fixed-point scaling, input
and output sample energy/peaks, added quantization EVM and profile uncertainty.
The decoder marks missing or ambiguous records rather than inventing zeros.
`radio_tx_rejects.csv` records rejected layouts, spans, power limits and profiles.
These absolute-mode CSVs and their joining rules are unchanged. Relative mode
adds the independent `relative_tx.csv`: each ID 58--64 record is one standalone
row, with only fields applicable to that record type filled. It never joins a
neighboring mapping, quality, configuration, erasure, MAC-bounds, or samples
record to fabricate a result; unavailable and missing values remain blank.
`ue_tx_control.csv` records the serving-SSB pathloss, closed-loop adjustment
state after calculation, supplied TPC increment and configured network p-Max for
supported PUCCH calculations and managed PUSCH calculations at their target
slot. A supplied increment can be suppressed by saturation. An absent network
limit remains unavailable in the CSV; it is not converted into zero. These
records can explain changes in requests, but do not prove transmission.
`ue_pathloss_state.csv` records when a serving-SSB pathloss first becomes
available or unavailable. Missing or invalid measurements defer new UL
scheduling without changing power-control adjustment state; elapsed protocol
timers continue. A later valid measurement permits scheduling again. This is
measurement availability, not an RF-fault restart or a guarantee of freshness.

When the UE skips an uplink grant before building its data block, the next
grant for that block still needs a payload. Once MAC supplies it, subsequent
retransmissions reuse the same data. The UE supports channel state information
(CSI) alongside uplink data. It skips a CSI-only PUSCH requested by DCI 0_1
because the current PHY always encodes a data block on that channel.

The first dedicated PUCCH support covers one PCell relation using the active
SSB, one matching P0 and pathloss-reference entry, and adjustment state i0.
Multiple relations, another reference signal, another serving cell or two
adjustment states are not supported by this controller. An unsupported MAC
power request produces `POWER_CONTROL` in `radio_tx_rejects.csv` and closes
managed TX admission. The ordinary fixed-amplitude path retains its prior
waveform behavior. This is a bounded implementation of the supported NR power
procedures, not a claim of complete 3GPP power-control conformance.

Estimated output remains a digital/profile estimate; backend acceptance and RF
emission are separate facts. Digital quantization EVM is not measured RF EVM.
A provisional conducted engineering fixture is not a calibrated flight profile.

The old T tracer UE_PHY_MEAS record has no gain-validity fields and reads legacy
averaging state. It is suppressed for managed gain contexts rather than emitting
stale values. Use the gain-aware flight records for this experimental branch.

## Extending the logging

The producer API and numeric field definitions are in
`common/utils/LOG/flight_recorder.h` and [EVENT_SCHEMA.md](EVENT_SCHEMA.md).
Add a stable event ID, a bounded call-site emission, documented units and field
meanings, and the decoder name. Never reuse an existing ID or change its field
meaning silently. An incompatible record-layout change requires a new schema
version and decoder support. Unknown event IDs in a recognized schema retain
their raw numeric fields as `UNKNOWN`, allowing later analysis without data
loss. Old captures remain readable by the current decoder.

Keep allocation, formatting, filesystem access, subprocesses and blocking work
out of radio producers. Add host observations to the asynchronous collector.
Register future `flight` features explicitly in the startup parser and provide
their implementation and tests before enabling them. The current feature
selection keeps recovery opt-in and does not change AGC behavior.

Decode after stopping a run:

```sh
python3 tools/flight_test/decode_events.py <run>/recorder --output <run>/decoded
```

The optional `mark_event.py --run <run> --flight flight01 --event takeoff` adds
an operator marker. It does not detect take-off automatically.

## Software checks and legacy collector entry point

Build OAI normally through CMake, including the required configuration and radio
plugins adjacent to the executable. With `ENABLE_TESTS=ON`, build
`flight_startup_fixture`, `flight_recorder_test`, `flight_monitor_test` and
`nas_lib_test`, then run:

```sh
ctest --test-dir <build> -R '^(flight_(startup|recorder|monitor)|nas_lib_test|test_radio_health)$' --output-on-failure
python3 -B tools/flight_test/tests/test_capture.py
python3 -B tools/flight_test/tests/test_decode_events.py
python3 -B tools/flight_test/tests/test_recovery.py
python3 -B tools/flight_test/tests/test_radio_health.py
```

The startup fixture uses the real config plugin, bootstrap and recorder but
contains no radio code. It checks config/CLI precedence, relative files,
default date directories, unique runs, unsupported features, and INT/TERM.
The recorder tests include sequential retention beyond eight files, byte caps,
free-space failure, lifecycle races and producer limits.

`capture.py` remains callable directly for existing automation. That entry
point requires an absolute executable and absolute configuration paths unless
`--working-directory` is supplied. It defaults to a private per-run working
directory; the integrated softmodem path supplies the original launch
directory automatically. The old systemd example is optional legacy material,
not an installation requirement or the flight activation mechanism.


With a managed `agc-mode` and flight logging, `radio_tx_level.csv` adds exact
whole-buffer digital energy/peak and converter-range counts for the first and
every64th admitted TX callback on either role. It includes the backend return
and reported TX gain when available. This is before-conversion digital evidence,
not measured RF power or proof of transmission; unselected buffers are not
covered. The feature observes only and does not change samples or TX gain.


For gain-controlled measurement debugging, `ue_ssb_measurements.csv` records each serving-SSB PHY acceptance or rejection together with raw SSS energy, generation, and noise/gain qualification. Proven adjacent context adds reported RXgain, device sample interval, sampled peak and near-rail counts. A valid driver gain readback alone does not make a clipped measurement suitable for pathloss calculation. Managed UE measurements and gNB noise averaging reject missing/malformed level summaries and observed near-rail samples while the RX controller retains raw overload evidence. The bounded radio sampling cannot prove that every sample was unclipped. Rejected UE updates retain the previous accepted scalar at MAC; this addition does not create a measurement-age policy. See `EVENT_SCHEMA.md` for the exact validity and loss-aware association rules.

Managed serving-SSB measurements are staged until the matching PBCH decode succeeds. A failed decode
cannot replace the verified MAC pathloss reference with noise or select a stronger but unconfirmed
SSB. Gain/noise qualification remains required, and raw overload evidence remains available to the
RX controller. The SSB CSV records whether PBCH confirmation was required, attempted and successful.
This is a conservative measurement-validity policy, not a claim that 3GPP requires a fresh PBCH CRC
for every RSRP observation. The absent-context baseline keeps its previous reporting order. The last
verified measurement is retained across a transient failed PBCH; that measurement policy adds no
expiry timer, TPC reset or minimum-power clamp. Decode selection keeps separate serving-PBCH failure
state, so retaining the verified reference does not prevent an eligible alternate SSB from being
tried after a serving decode failure.

A newly accepted contention-based RAR starts a fresh Msg3 power-control initialization. Its initial
adjustment uses that random-access attempt's ramp and RAR TPC, rather than inheriting the previous
connected-mode PUSCH adjustment. Subsequent retransmissions retain their accumulated state; CFRA
and ordinary C-RNTI grants do not take this initialization path.
Positive RX tracking and acquisition-search steps retain the policy deadband below
the sampled-peak overload threshold. This reserve avoids targeting the overload edge directly. The shared envelope
below also retains stronger-burst evidence across quieter receive windows.
Overload reduction remains immediate subject to the existing actuation cooldown;
the finite sample observations do not prove that all received peaks were measured.

The RX policies also share an input-referred peak envelope across gain changes.
It attacks stronger observed peaks immediately and releases at an initial
engineering rate of 3 dB/s, so a quiet receive window cannot immediately undo
headroom protection for a stronger burst. The retained envelope limits increases;
raw overload still controls reductions. `radio_rx_peak_envelope.csv` records that
constraint separately from the instantaneous peak in `radio_rx_decisions.csv`.
