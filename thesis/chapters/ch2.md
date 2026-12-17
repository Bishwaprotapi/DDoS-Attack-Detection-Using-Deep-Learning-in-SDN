# Chapter 2: Literature Review
## 2.1 Introduction
The review covers 34 recorded sources (Appendix A / `research/literature_review.xlsx`): 30 provided articles whose metadata were verified against Crossref and four additional sources. It is **not** a systematic review: searches in IEEE Xplore, ScienceDirect, ACM DL, Scopus and Web of Science could not be run in this environment, and the target of 60–100 references was not reached. Statements are limited to what the sources' abstracts (and, for GCTNetwork, full text) say.
## 2.2 DDoS Attacks
DDoS attacks overwhelm a victim with traffic from many sources; volumetric floods (SYN, UDP, ICMP) differ from low-rate attacks that mimic legitimate behaviour [yin2024a, you2026indepth]. In InSDN, DoS and DDoS are generated with tools such as hping3-style floods from spoofed or fixed sources [elsayed2020insdn].
## 2.3 Software-Defined Networking
SDN decouples control and data planes; the controller (e.g. ONOS, Ryu) installs flow rules in switches (OVS) and can poll flow statistics, which makes flow-based detection natural [tang2020deepids, musumeci2021machinelearningenabled].
## 2.4 SDN Security Challenges
The controller is a single point of failure, the southbound channel can be saturated, and flow-table memory is limited. Dataset realism is a recurring concern: [bahashwan2023a] reports that private synthetic datasets, followed by unrealistic datasets, dominate evaluations.
## 2.5 Traditional Detection Techniques
Entropy- and statistics-based detectors are lightweight and deployable in controllers: entropy plus clustering [hassan2024an], entropy with ensemble learning [yu2021a], entropy with KL divergence on controller logs [bhattacharya2026employing] and sliding-window statistical filters [you2026indepth] are examples; they typically need thresholds tuned to a topology and offer little help in multiclass attack categorisation.
## 2.6 Machine Learning-Based Detection
Tree ensembles and classical learners remain strong: a hybrid RF–XGBoost on OpenFlow statistics [mahar2026a], RF after binary grey-wolf feature selection [liu2023a], P4-assisted ML detection of SYN floods [musumeci2021machinelearningenabled]. These results motivate including RF, XGBoost and LightGBM as baselines here.
## 2.7 Deep Learning-Based Detection
DeepIDS evaluated a DNN and GRU-RNN inside an SDN controller on NSL-KDD and measured throughput, latency and resource use [tang2020deepids]; RNNs with cross-feature selection reduced controller-side false positives [mansoor2023deep]; hybrid CNN-GRU and multi-network hybrids reached very high accuracies [elshewey2025ddos, elubeyd2023hybrid]; attention-enhanced DNNs with an F-balanced loss target false-positive reduction [naeen2025enhancing]; CNN-LSTM variants and a Transformer were compared on InSDN [ataa2024intrusion]; SAE-CNN-LSTM combined with Mininet/Ryu experiments reported 99.1 % accuracy [mehra2026saecnnlstmbased]; a CNN/BiLSTM arbitration network addressed low-rate attacks [yin2024a].
## 2.8 Transformer-Based Detection
Transformers model interactions among features: a cloud NIDS [long2024a], multi-scale Transformers [xi2024a], transformer transfer learning for imbalanced traffic [ullah2024idsint] and a DDoS-specific Transformer with 99.9 % accuracy on a reconstructed CIC-DDoS2019 [li2025a]. FT-Transformer [gorishniy2021revisiting] is a general tabular architecture that is not IDS-specific.
## 2.9 Graph Neural Networks
GNN-based detectors represent IP addresses as nodes and flows as edges: hierarchical ensembles [abubakar2024ftgnete], multi-scale ensembles [hayder2026a], adversarially trained GNNs [chatterjee2026robust], self-supervised multi-head attention GNNs [diao2026selfsupervised], topology-aware GNN-IDS [yang2026network], and a spatial-temporal GCN-Transformer in vehicular networks [zhang2025a]. GCTNetwork [kalafy2025dynamic] adds gated edge-conditioned layers, an edge-aware LSTM across snapshots and graph attention, reporting 94.08 % accuracy and F1 93.27 % on an SDN dataset.
## 2.10 Attention Mechanisms
Attention appears as feature weighting [naeen2025enhancing], as Transformer self-attention, as graph attention, and as "arbitration" re-weighting [yin2024a]. Whether attention weights explain predictions is contested; this thesis tests agreement with Integrated Gradients rather than assuming it.
## 2.11 Kolmogorov–Arnold Networks
KANs place learnable univariate functions (B-splines) on edges [liu2024kan]. In intrusion detection, CKAN [wang2025an] combines convolution, KAN and attention for interpretable compact models on IoT data, and TFKAN [fares2025tfkan] replaces the Transformer MLP with KAN layers. We found no SDN-specific KAN study in the examined sources.
## 2.12 Existing Research Comparison
Table 2.1 summarises representative studies. Most evaluate on one dataset, report accuracy/F1, and do not report duplicate handling, cross-environment tests, perturbation robustness or inference cost (exceptions: [tang2020deepids] reports resource use).

[[table:lit_compare.csv|Representative studies and what they report (from abstracts)]]

## 2.13 Research Gaps
(Full table: `research/research_gap_analysis.md`.) G1: evaluation realism and dataset suitability [bahashwan2023a]; G2: very high scores with unreported leakage control ([elubeyd2023hybrid, li2025a, xi2024a] — abstract-level observation only); G3: lack of cross-environment testing; G4: little quantified robustness to degraded conditions; G5: limited efficiency/interpretability reporting; G6: possible topology artefacts in IP-based graphs. None is claimed novel.
## 2.14 Chapter Summary
Deep learning for SDN-DDoS detection is active and reports high accuracy, but the examined literature leaves evaluation hygiene, generalisation, robustness and cost under-reported. The next chapter describes the methodology designed to address these points.
