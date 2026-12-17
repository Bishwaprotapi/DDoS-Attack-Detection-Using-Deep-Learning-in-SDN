# Dataset Investigation

Status legend: **verified-local** = inspected in this workspace; **web-verified** = description read from a search result (not downloaded); **not checked**.

## 1. InSDN (primary) — verified-local
* **Source:** Elsayed, Le-Khac, Jurcut, *InSDN: A Novel SDN Intrusion Dataset*, IEEE Access 8 (2020), doi:10.1109/ACCESS.2020.3022633 (PDF in `Refernce Paper/p (24).pdf`). Files in `InSDN_DatasetCSV/`: `Normal_data.csv`, `OVS.csv`, `metasploitable-2.csv`. Licence/usage terms: **not checked** (consult the dataset landing page before redistribution; the CSVs are not redistributed by this repository's publication files).
* **Collection:** flows extracted with CICFlowMeter from an SDN testbed (ONOS/Mininet/OVS), attacks launched from Kali against OVS-hosted and Metasploitable-2 victims (from the dataset paper).
* **Records (measured here, `results/metrics/dataset_audit.json`):** Normal 68,424 · OVS 138,722 · Metasploitable-2 136,743 = **343,889**; 84 columns (78 numeric features + Flow ID, Src/Dst IP, Src/Dst Port, Protocol, Timestamp, Label).
* **Labels (measured):** Normal; OVS: DoS 52,471, DDoS 48,413 (label `"DDoS "` with trailing space), Probe 36,372, BFA 1,110, Web-Attack 192, BOTNET 164; Metasploitable-2: DDoS 73,529, Probe 61,757, DoS 1,145, BFA 295, U2R 17.
* **Quality findings (measured):** no NaN/inf; 14 (Normal) / 12 (OVS, Meta2) constant columns; negative values in duration/IAT/`Init Fwd/Bwd Win Byts`; **feature-identical duplicate rows = 159,068 of 343,889 (46 %)**, concentrated in DDoS (DDoS drops from ≈122 k to 1,520 rows after de-duplication); **identifier leakage**: DDoS flows have ≈1 distinct (spoofed) source IP per flow while DoS/Probe/BFA come from a few hosts; each attack class was captured in its own time session, so a global chronological split is impossible; timestamps are non-monotonic in file order and the date format is ambiguous (`format="mixed"` parsing used).
* **Limitations:** lab-generated, single testbed, strongly imbalanced rare classes (U2R 17, BOTNET 164, Web-Attack 192), not Bangladesh-specific.

## 2. Other candidate datasets (not used for results)
| Dataset | Status | What was verified | Why not used here |
|---|---|---|---|
| DDoS attack SDN Dataset (Ahuja et al., Mendeley Data `jxpfjc64kr`) | web-verified | Mininet + Ryu; 23 features, some switch-extracted, some computed; ~104k rows; binary label (benign / TCP-SYN, UDP, ICMP attack); 10 topologies | Different (OpenFlow switch-statistics) feature definitions from InSDN's CICFlowMeter features; no principled alignment → cross-dataset test not valid. Not downloaded. |
| HLD-DDoSDN (Bahashwan et al., PLoS ONE 2024, doi:10.1371/journal.pone.0297548) | web-verified | Mininet + POX; high- and low-rate ICMP/TCP/UDP floods; Scapy-generated, spoofed IPs; labels 0–3 | The "LR-HR DDoS 2024" in the brief was **not found under that name**; HLD-DDoSDN is the closest match. Different feature set; not downloaded. |
| LDDoS datasets in the SDN environment (Mendeley, 2025) | web-verified | Low-rate only (Slow HTTP/SYN/UDP/Slowloris) | Low-rate only; not downloaded. |
| CIC-DDoS2019 | not downloaded | Widely cited (several provided PDFs use it); not SDN-captured | Large, registration-gated, different feature extraction; not an SDN capture. |

**Consequence:** no cross-*dataset* result is claimed. Section 27 of the notebook evaluates cross-*capture* shift inside InSDN instead and says so.

## 3. Bangladesh requirement
* Search result: the only Bangladesh-linked public dataset found is **BUET-DDoS2020** (Mendeley Data, CC BY 4.0; DDoS generated with hping3/mausezahn/wreckuests, captured with tcpdump; benign traffic lab-captured, **not a production ISP capture**, not SDN). No public dataset of real Bangladeshi ISP/SDN flows was found.
* InSDN is **not** Bangladesh-specific and must not be described as such.
* A Mininet/OVS/Ryu simulation is prepared in `sdn_integration/` (not executed: needs Linux). The notebook's Bangladesh-contextualised section is a **profile-based offline perturbation study with assumed parameters**, not real measurements.
