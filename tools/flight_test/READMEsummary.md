# Flight Test Quick Guide

## Run a Flight Test With Two or Three Computers

Choose **A** or **B** below. Both use the normal OAI modem commands with just
`-O`. The [n28 X310 profiles](../../targets/PROJECTS/GENERIC-NR-5GC/CONF)
enable logging, filtered packet capture, automatic recovery, continuous RX gain
control, relative TX power control, bidirectional iperf3 traffic at 1.1 Mbit/s
per direction and local HTML reports.

**Before you start**, use the same commit on both radio computers. Run each
command from the repository root so the nrUE finds `uecap.n28.siso.5MHz.xml`.
Check the USRP settings, RF connections and power limits for your setup.
Start the 5G core and match the UE subscriber, DNN and slice to it. Check
Python 3, iperf3 and dumpcap on both radio computers. Leave port 5201
free on the gNB. See the
[first-run checks](README.md#before-the-first-run) for details.

### A. The gNB and Core Share a Computer

1. Check the AMF address (`192.168.70.132` here). The gNB's
   `flight-traffic-bind` and the nrUE's `flight-traffic-peer` must both
   point to the reachable gNB address (`192.168.70.129` here).
2. Start the gNB. Its `logx` setting collects AMF, SMF and UPF logs locally.
   You can skip `flight_auxiliary.py`.

   ```sh
   sudo cmake_targets/ran_build/build/nr-softmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.n28.25prb.x310.flight.conf
   ```

3. Once the gNB connects to the AMF, start the nrUE on the other computer.

   ```sh
   sudo cmake_targets/ran_build/build/nr-uesoftmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.flight.conf
   ```

### B. The Core Runs on a Third Computer

1. Replace `10.6.61.10` in both `remote5gc` profiles with the **gNB's LAN
   address**. Check the prefix and [routes to the AMF and UPF](README.md#using-a-separate-core-host).
   The UE reaches the gNB through its data tunnel.
2. On the **core computer** only, use the same `tools/flight_test/` directory
   and run the following command from its repository root if you want core
   logs and packets. It records for 600 seconds from launch.
   Allow enough time for startup and shutdown. Ctrl-C ends collection early.

   ```sh
   sudo python3 tools/flight_test/flight_auxiliary.py \
     --output "$HOME/flight-captures/core" --run-id takeoff1 \
     --duration 600 --core-logs amf smf upf --pcap
   ```

3. Start the gNB on its own computer.

   ```sh
   sudo cmake_targets/ran_build/build/nr-softmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/gnb.n28.25prb.x310.remote5gc.flight.conf
   ```

4. Once the gNB connects to the AMF, start the nrUE.

   ```sh
   sudo cmake_targets/ran_build/build/nr-uesoftmodem \
     -O targets/PROJECTS/GENERIC-NR-5GC/CONF/nrue.n28.25prb.x310.remote5gc.flight.conf
   ```

### Check the Connection and Combine the Reports

1. Look for an IP on `oaitun_ue1` and nonzero `[TRAFFIC]` receiver rates
   on both computers. The gNB receives uplink traffic and the nrUE receives downlink traffic.
2. Press Ctrl-C on the nrUE, then on the gNB, then on the separate collector
   if still running. Wait for the commands to finish. Both modems print the
   path to their HTML file under `cmake_targets/log/FlightTests/YYYY-MM-DD/`.
3. Copy `report/gNBreport.html` and `report/nrUEreport.html` to your laptop.
   Open **gNBreport.html** in Firefox, click **Import nrUE Report** and
   select **nrUEreport.html**. Click **Save Combined Report** to download
   a standalone **report.html**. You can reopen it offline.
4. The browser combines the plotted data, including any core logs collected
   on the gNB. For a third computer's logs, keep the `auxiliary-*` directory
   printed by the collector and both complete modem session directories.
   Follow [Combine Full Recordings](README.md#combine-full-recordings) to include them.

For another test, append `--flight-run-id takeoff2` to both modem commands
and change the separate collector's label to `--run-id takeoff2`. Matching
labels help you select the files. Check the clocks before the test because
the report uses each computer's UTC time to align the recordings.

### Optional Settings

| Selection | What You Get |
|---|---|
| `log` | RAN logs, timestamped radio/protocol events and host observations. |
| `logx` | Everything in `log`, plus local AMF, SMF and UPF logs. |
| `pcap` | Bounded packet capture, using the default connection/traffic filter. |
| `report` | A standalone HTML report after the run. |
| `recovery` | Automatic process recovery under the documented conditions. |
| `traffic` | Automatic iperf3 and receiver-delivery measurements. |

The command-line `--flight` list replaces the config's feature list. To use
your own iperf3, remove `traffic` from both configs. If iperf3 is missing or
incompatible, automatic traffic prevents modem startup. See
[traffic settings](README.md#automatic-udp-traffic).

Use `--flight-core-logs amf` for AMF only. An explicit list replaces the
three defaults. See [core log options](README.md#core-logs-and-packet-capture).
Packet capture stops at its quota (512 MiB or one hour by default).
Keep packet files private. See [capture options](README.md#automatic-packet-capture).

`--flight-recovery-stall` watches for local radio processing to stop making
progress. The default wait is 10 seconds. `--flight-recovery-attempt` gives
the nrUE 120 seconds by default to establish or restore its connection after
synchronization or loss of protocol context. It stops during cell search and
starts again when the nrUE synchronizes. Packet loss alone does not start either timer.
In **Watchdog and Restart Times**, check Shutdown for the time the modem
took to exit and Retry Wait for the delay still left after cleanup.
[Recovery conditions](README.md#automatic-ue-recovery).

Use `--flight-output` to choose another output directory. Each session
also saves `summary.txt` and `summary.json`. Open a graph's help for units,
sampling and missing values. If an HTML report is missing, check
`report_status.json` and [regenerate it from the recordings](README.md#combine-full-recordings).
