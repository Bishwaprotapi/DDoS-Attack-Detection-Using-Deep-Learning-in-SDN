# SDN integration (optional, disabled by default)
* **Status: prepared, NOT executed.** Development machine is Windows; Mininet/OVS/Ryu need Linux. No Mininet-generated results exist in this repository.
* Live detection in the web app stays disabled (`LIVE_SDN_ENABLED=false`) until an authorised isolated lab is configured.
* Profiles in `mininet/topology_profiles.py` are **assumed illustrative parameters**, not measured Bangladeshi ISP conditions.
* Flow statistics from `controller/flow_stats_collector.py` are OpenFlow counters (packets/bytes/duration) — a **different, much smaller feature set than InSDN's CICFlowMeter features**; models trained on InSDN cannot be applied to them without a re-derived feature mapping or CICFlowMeter on mirrored traffic. This is the main obstacle to genuine live detection.
* Safety: attacks may run only between Mininet hosts in a throw-away VM. Never target public or third-party systems.
Steps: `sudo apt install mininet openvswitch-switch hping3 && pip install ryu` → `FLOW_LABEL=benign ryu-manager controller/flow_stats_collector.py &` → `sudo python3 mininet/topology_profiles.py --profile mobile-like --duration 120`.
