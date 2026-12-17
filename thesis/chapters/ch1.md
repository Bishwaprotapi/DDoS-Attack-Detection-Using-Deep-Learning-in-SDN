# Chapter 1: Introduction
## 1.1 Background
Software-Defined Networking (SDN) separates the control plane from the data plane and places network intelligence in a logically centralised controller that programs forwarding devices such as Open vSwitch (OVS) through protocols like OpenFlow. This centralisation simplifies management but concentrates risk: the controller, the control channel and the flow tables of the switches are attractive targets for Distributed Denial-of-Service (DDoS) attacks that exhaust bandwidth, controller CPU or switch memory [bahashwan2023a, mansoor2023deep]. Detection systems therefore need to operate on flow statistics that an SDN controller or an attached monitor can obtain, and they need to distinguish volumetric floods from reconnaissance, brute-force and application-layer attacks.
Deep learning has been widely applied to this task, from recurrent models inside the controller [tang2020deepids, mansoor2023deep] to hybrid CNN-recurrent architectures [elubeyd2023hybrid, elshewey2025ddos], Transformers [ataa2024intrusion, li2025a, xi2024a] and, more recently, graph neural networks that model hosts and flows as a graph [kalafy2025dynamic, hayder2026a, abubakar2024ftgnete]. Reported accuracies frequently exceed 99 %, which raises a methodological question that motivates this thesis: how much of such performance survives when duplicated records, identifier columns and session structure are controlled?
## 1.2 Research Motivation
Three observations motivate the work. First, a systematic review of 70 studies found that private synthetic and otherwise unrealistic datasets dominate the SDN-DDoS literature [bahashwan2023a]. Second, the InSDN dataset [elsayed2020insdn] is one of few datasets captured on an SDN platform, yet our audit (Chapter 4) shows that it contains a very large share of feature-identical rows and identifier columns that reveal the class. Third, new architectural families (feature-token Transformers [gorishniy2021revisiting], Kolmogorov–Arnold networks [liu2024kan, fares2025tfkan], dynamic graph networks [kalafy2025dynamic]) have rarely been compared with each other, with strong tree-ensemble baselines, and under identical leakage-controlled protocols.
## 1.3 Problem Statement
Given flow-level statistics from an SDN testbed, how well do modern deep architectures detect and classify DDoS and related attacks when evaluation is protected against duplicate, identifier, source/session and preprocessing leakage, and how do they behave under environment shift, degraded network conditions, limited compute and requests for explanation?
## 1.4 Research Questions
- **RQ1.** How do HybridAttentionNet, FT-Transformer, GCTNetwork and Trans-KAN compare with each other and with classical baselines on binary and multiclass detection under a leakage-controlled protocol?
- **RQ2.** How much do the components of the project-defined HybridAttentionNet (attention, CNN, BiLSTM, MLP branch, adaptive fusion) and of GCTNetwork (edge-aware LSTM, graph attention) contribute?
- **RQ3.** How well do the models generalise from one InSDN capture environment to another?
- **RQ4.** How robust are they to feature-level emulations of packet loss, latency, load, bandwidth limits, noise, missing features and class imbalance?
- **RQ5.** What is their computational cost, and which input features do they rely on?
## 1.5 Research Objectives
(O1) Audit InSDN and design a leakage-controlled protocol; (O2) implement the four architectures and baselines in one notebook; (O3) evaluate binary and multiclass detection with multiple seeds and statistical tests; (O4) run ablation, cross-capture, robustness, efficiency and explainability studies; (O5) build an offline detection web application that uses the exported artifacts; (O6) document limitations honestly.
## 1.6 Research Contributions
1. A measured dataset-quality audit of InSDN (duplicates, identifier leakage, session structure) and a documented leakage-controlled split protocol.
2. A single-notebook, same-protocol comparison of four architectures against LR, RF, XGBoost, LightGBM and simple neural baselines, with multi-seed statistics.
3. Ablation, cross-capture, perturbation-robustness, efficiency and explainability studies, including a faithfulness check of attention weights.
4. A functional offline-detection web application (FastAPI + React) that applies the exact exported preprocessing.
**What is not claimed:** no new state-of-the-art architecture; the contribution is methodological and empirical. Novelty claims were not checked against an exhaustive literature search.
## 1.7 Research Scope
InSDN flow records (CICFlowMeter features) with eight classes; offline evaluation; CPU-only training. Out of scope: packet-level payload analysis, real ISP data, live controller deployment, adversarial-evasion attacks, mitigation.
## 1.8 Research Significance
For practitioners the study shows which published model families remain competitive once evaluation inflation is removed and what they cost at inference; for researchers it provides a reproducible protocol and a list of dataset pitfalls.
## 1.9 Thesis Organization
Chapter 2 reviews the literature; Chapter 3 describes methodology; Chapter 4 reports implementation and results; Chapter 5 documents the web application; Chapter 6 concludes.
