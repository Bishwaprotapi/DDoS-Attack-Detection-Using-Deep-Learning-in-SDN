# Literature Review Table

*34 recorded sources (30 provided PDFs verified through Crossref; 4 additional). **Target of 60–100 not met** — see README sheet in the xlsx. Limitation column is the reviewer's assessment, not a claim by the authors.*

## [1] Dynamic graph neural network-based framework to increase detection accuracy in SDN under DDOS
- **Authors:** Kalafy, Saad Ahmed Ali; Pashazadeh, Saied; Salehpour, Pedram
- **Year / venue:** 2025 — Scientific Reports
- **DOI:** 10.1038/s41598-025-32102-x
- **Dataset:** 'SDN Dataset' (paper also discusses InSDN)
- **Architecture/method:** GCTNetwork: Gated Conv. Temporal layers + Edge-Aware LSTM + GAT, edge classification
- **Reported findings:** Acc 94.08%, F1 93.27%, False Alarm Index 0.06 (paper abstract)
- **Limitation / gap relation (reviewer):** Graph nodes built from IP/port identifiers; no cross-dataset or perturbation test in abstract. Model reproduced in this work.
- **Verification:** provided PDF + Crossref-verified metadata

## [2] Enhancing SDN security with deep learning and F-balanced cross-entropy for DDoS detection
- **Authors:** Naeen, Hossein Monshizadeh; Ghadamyari, Malihe; Barmar, Mobin
- **Year / venue:** 2025 — Scientific Reports
- **DOI:** 10.1038/s41598-025-18826-w
- **Dataset:** SDN/DDoS benchmarks (CICIDS2017, NSL-KDD, CICDDoS2019 mentioned)
- **Architecture/method:** AECE: attention-enhanced DNN with F-balanced cross-entropy loss
- **Reported findings:** Targets false-positive/negative reduction (abstract)
- **Limitation / gap relation (reviewer):** Single-dataset evaluations typical; robustness not in abstract.
- **Verification:** provided PDF + Crossref-verified metadata

## [3] A hybrid machine learning approach for detecting DDoS attacks in software-defined networks
- **Authors:** Mahar, Iftekhar Ahmed; Aziz, Kamran; Chakrabarti, Prasun; Ahmed, Naveed; Ladan, Mohamad; Javed, Yasir
- **Year / venue:** 2026 — Scientific Reports
- **DOI:** 10.1038/s41598-026-35458-w
- **Dataset:** Own SDN testbed (Ryu + Open vSwitch) dataset
- **Architecture/method:** Hybrid RF + XGBoost with OpenFlow flow/port statistics features
- **Reported findings:** Acc 99.36%
- **Limitation / gap relation (reviewer):** Tree ensemble, lab-collected data; no cross-environment test in abstract.
- **Verification:** provided PDF + Crossref-verified metadata

## [4] An entropy and machine learning based approach for DDoS attacks detection in software defined networks
- **Authors:** Hassan, Amany I.; El Reheem, Eman Abd; Guirguis, Shawkat K.
- **Year / venue:** 2024 — Scientific Reports
- **DOI:** 10.1038/s41598-024-67984-w
- **Dataset:** CIC-IDS2017, CSE-CIC-2018, CICDDoS2019
- **Architecture/method:** Entropy detection + k-means clustering
- **Reported findings:** Effective for sudden/rapid attacks (abstract)
- **Limitation / gap relation (reviewer):** Not deep learning; datasets are not SDN-captured.
- **Verification:** provided PDF + Crossref-verified metadata

## [5] Detection and mitigation of DDoS attacks based on multi-dimensional characteristics in SDN
- **Authors:** Wang, Kun; Fu, Yu; Duan, Xueyuan; Liu, Taotao
- **Year / venue:** 2024 — Scientific Reports
- **DOI:** 10.1038/s41598-024-66907-z
- **Dataset:** Mininet/Ryu experiments; InSDN & CIC-DDoS2019 mentioned in text
- **Architecture/method:** Two-stage: port-statistics coarse detection + multi-dimensional deep conv. classifier (wavelet+CNN) + attack tracing
- **Reported findings:** Fast, low statistics overhead (abstract)
- **Limitation / gap relation (reviewer):** Exact numeric results not extracted.
- **Verification:** provided PDF + Crossref-verified metadata

## [6] DDoS classification of network traffic in software defined networking SDN using a hybrid convolutional and gated recurrent neural network
- **Authors:** Elshewey, Ahmed M.; Abbas, Safia; Osman, Ahmed M.; Aldakheel, Eman Abdullah; Fouad, Yasser
- **Year / venue:** 2025 — Scientific Reports
- **DOI:** 10.1038/s41598-025-13754-1
- **Dataset:** SDN traffic dataset (SMOTE-balanced 24,500 samples)
- **Architecture/method:** MLP, 1D-CNN, LSTM, GRU, RNN vs proposed CNN-GRU, binary
- **Reported findings:** Binary classification; metrics see paper
- **Limitation / gap relation (reviewer):** SMOTE before/after split handling and feature-axis 'temporal' reshaping are risks (reviewer note); binary only.
- **Verification:** provided PDF + Crossref-verified metadata

## [7] Intrusion detection in software defined network using deep learning approaches
- **Authors:** Ataa, M. Sami; Sanad, Eman E.; El-khoribi, Reda A.
- **Year / venue:** 2024 — Scientific Reports
- **DOI:** 10.1038/s41598-024-79001-1
- **Dataset:** InSDN
- **Architecture/method:** Hybrid CNN-LSTM vs Transformer encoder
- **Reported findings:** Transformer with 48 features best (abstract); acc/prec/rec/F1
- **Limitation / gap relation (reviewer):** Evaluation split/leakage handling not stated in abstract.
- **Verification:** provided PDF + Crossref-verified metadata

## [8] FTG-Net-E: A hierarchical ensemble graph neural network for DDoS attack detection
- **Authors:** Abu Bakar, Rana; De Marinis, Lorenzo; Cugini, Filippo; Paolucci, Francesco
- **Year / venue:** 2024 — Computer Networks
- **DOI:** 10.1016/j.comnet.2024.110508
- **Dataset:** CICIDS2017, UNSW-NB15 (text)
- **Architecture/method:** FTG-Net-E hierarchical GNN ensemble
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Not SDN-specific datasets.
- **Verification:** provided PDF + Crossref-verified metadata

## [9] Hybrid Deep Learning Approach for Automatic DoS/DDoS Attacks Detection in Software-Defined Networks
- **Authors:** Elubeyd, Hani; Yiltas-Kaplan, Derya
- **Year / venue:** 2023 — Applied Sciences
- **DOI:** 10.3390/app13063828
- **Dataset:** Two datasets (CIC-DDoS2019 etc. mentioned)
- **Architecture/method:** Hybrid of three deep-learning algorithms
- **Reported findings:** Acc 99.81% and 99.88% on two datasets
- **Limitation / gap relation (reviewer):** Near-ceiling accuracies; duplicate/leakage handling not stated.
- **Verification:** provided PDF + Crossref-verified metadata

## [10] DeepIDS: Deep Learning Approach for Intrusion Detection in Software Defined Networking
- **Authors:** Tang, Tuan Anh; Mhamdi, Lotfi; McLernon, Des; Zaidi, Syed Ali Raza; Ghogho, Mounir; El Moussa, Fadi
- **Year / venue:** 2020 — Electronics
- **DOI:** 10.3390/electronics9091533
- **Dataset:** NSL-KDD
- **Architecture/method:** DNN and GRU-RNN inside SDN controller
- **Reported findings:** Acc 80.7% (DNN), 90% (GRU-RNN); throughput/latency/resource tests
- **Limitation / gap relation (reviewer):** Outdated non-SDN dataset (NSL-KDD); includes useful resource-utilisation evaluation.
- **Verification:** provided PDF + Crossref-verified metadata

## [11] Deep Learning-Based Approach for Detecting DDoS Attack on Software-Defined Networking Controller
- **Authors:** Mansoor, Amran; Anbar, Mohammed; Bahashwan, Abdullah; Alabsi, Basim; Rihan, Shaza
- **Year / venue:** 2023 — Systems
- **DOI:** 10.3390/systems11060296
- **Dataset:** Benchmark dataset (UNSW-NB15 mentioned)
- **Architecture/method:** Cross-feature selection + RNN
- **Reported findings:** Avg acc 94.186%, prec 92.146%, FPR 8.114%, F1 94.276%
- **Limitation / gap relation (reviewer):** Relatively high FPR; non-SDN-native data (author's own stated motivation).
- **Verification:** provided PDF + Crossref-verified metadata

## [12] A Systematic Literature Review on Machine Learning and Deep Learning Approaches for Detecting DDoS Attacks in Software-Defined Networking
- **Authors:** Bahashwan, Abdullah Ahmed; Anbar, Mohammed; Manickam, Selvakumar; Al-Amiedy, Taief Alaa; Aladaileh, Mohammad Adnan; Hasbullah, Iznan H.
- **Year / venue:** 2023 — Sensors
- **DOI:** 10.3390/s23094441
- **Dataset:** 70 primary studies (2014-2022)
- **Architecture/method:** SLR on ML/DL SDN-DDoS detection
- **Reported findings:** Private synthetic and unrealistic datasets most common
- **Limitation / gap relation (reviewer):** Supports the dataset-realism/generalisation gap.
- **Verification:** provided PDF + Crossref-verified metadata

## [13] A Transformer-based network intrusion detection approach for cloud security
- **Authors:** Long, Zhenyue; Yan, Huiru; Shen, Guiquan; Zhang, Xiaolu; He, Haoyang; Cheng, Long
- **Year / venue:** 2024 — Journal of Cloud Computing
- **DOI:** 10.1186/s13677-023-00574-9
- **Dataset:** NSL-KDD (text)
- **Architecture/method:** Transformer-based NIDS for cloud
- **Reported findings:** Acc >93%, comparable to CNN-LSTM
- **Limitation / gap relation (reviewer):** Old dataset; no SDN.
- **Verification:** provided PDF + Crossref-verified metadata

## [14] An intrusion detection model based on Convolutional Kolmogorov-Arnold Networks
- **Authors:** Wang, Zhen; Zainal, Anazida; Siraj, Maheyzah Md; Ghaleb, Fuad A.; Hao, Xue; Han, Shaoyong
- **Year / venue:** 2025 — Scientific Reports
- **DOI:** 10.1038/s41598-024-85083-8
- **Dataset:** CICIoT2023, CICIoMT2024
- **Architecture/method:** Convolutional KAN (CKAN) with attention
- **Reported findings:** Interpretable, compact (abstract)
- **Limitation / gap relation (reviewer):** IoT data; not SDN; KAN-in-SDN unexplored there.
- **Verification:** provided PDF + Crossref-verified metadata

## [15] A Transformer-Based Framework for DDoS Attack Detection via Temporal Dependency and Behavioral Pattern Modeling
- **Authors:** Li, Yi; Deng, Xingzhou; Yang, Ang; Gao, Jing
- **Year / venue:** 2025 — Algorithms
- **DOI:** 10.3390/a18100628
- **Dataset:** CIC-DDoS2019 (reconstructed)
- **Architecture/method:** Transformer modelling temporal/behavioural patterns
- **Reported findings:** Acc 99.9%, P/R/F1 100%
- **Limitation / gap relation (reviewer):** Perfect scores on a reconstructed dataset suggest ceiling/leakage risk (reviewer note).
- **Verification:** provided PDF + Crossref-verified metadata

## [16] IDS-INT: Intrusion detection system using transformer-based transfer learning for imbalanced network traffic
- **Authors:** Ullah, Farhan; Ullah, Shamsher; Srivastava, Gautam; Lin, Jerry Chun-Wei
- **Year / venue:** 2024 — Digital Communications and Networks
- **DOI:** 10.1016/j.dcan.2023.03.008
- **Dataset:** NSL-KDD, CICIDS2017, UNSW-NB15 (text)
- **Architecture/method:** IDS-INT: transformer transfer learning + SMOTE + CNN-LSTM
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Oversampling on imbalance; non-SDN.
- **Verification:** provided PDF + Crossref-verified metadata

## [17] A novel multi-scale network intrusion detection model with transformer
- **Authors:** Xi, Chiming; Wang, Hui; Wang, Xubin
- **Year / venue:** 2024 — Scientific Reports
- **DOI:** 10.1038/s41598-024-74214-w
- **Dataset:** NSL-KDD, CIC-DDoS2019, UNSW-NB15
- **Architecture/method:** IDS-MTran multi-scale transformer
- **Reported findings:** Acc >99% on all three
- **Limitation / gap relation (reviewer):** No SDN-specific dataset; no cross-dataset shown in abstract.
- **Verification:** provided PDF + Crossref-verified metadata

## [18] A novel multi-scale CNN and Bi-LSTM arbitration dense network model for low-rate DDoS attack detection
- **Authors:** Yin, Xiaochun; Fang, Wei; Liu, Zengguang; Liu, Deyong
- **Year / venue:** 2024 — Scientific Reports
- **DOI:** 10.1038/s41598-024-55814-y
- **Dataset:** ISCX-2016-SlowDoS
- **Architecture/method:** MSCBL-ADN: multi-scale CNN + BiLSTM + arbitration + dense
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Low-rate focus; not SDN.
- **Verification:** provided PDF + Crossref-verified metadata

## [19] Robust DDoS detection based on adversarial trained graph neural networks with proximal optimization
- **Authors:** Chatterjee, Saswati
- **Year / venue:** 2026 — Social Network Analysis and Mining
- **DOI:** 10.1007/s13278-026-01578-4
- **Dataset:** CIC-IDS2017, BoT-IoT
- **Architecture/method:** GNN + adversarial training (min-max) + proximal optimisation
- **Reported findings:** Outperforms CNN/LSTM/GNN baselines
- **Limitation / gap relation (reviewer):** Robustness to adversarial perturbation; not SDN.
- **Verification:** provided PDF + Crossref-verified metadata

## [20] A Multi-Scale Graph Neural Networks Ensemble Approach for Enhanced DDoS Detection
- **Authors:** Hayder, Noor Mueen Mohammed Ali; Seno, Seyed Amin Hosseini; Noori, Hamid; Zabihzadeh, Davood; Manaa, Mehdi Ebady
- **Year / venue:** 2026 — Computers, Materials &amp; Continua
- **DOI:** 10.32604/cmc.2025.073236
- **Dataset:** UNSW-NB15, CICIDS2017, CICDDoS2019
- **Architecture/method:** Multi-scale GNN ensemble (macro/micro)
- **Reported findings:** Better acc/recall than ML/DL baselines; high- and low-rate DDoS
- **Limitation / gap relation (reviewer):** Non-SDN datasets.
- **Verification:** provided PDF + Crossref-verified metadata

## [21] Self-supervised graph neural networks for network intrusion detection in cloud-edge collaboration environments
- **Authors:** Diao, Haiyang; Li, Xiang; Zhang, Wan; Yu, Yan Sibyl; Wang, Ye; Zhang, Jing
- **Year / venue:** 2026 — Journal of Cloud Computing
- **DOI:** 10.1186/s13677-026-00847-z
- **Dataset:** three benchmarks (Bot-IoT, ToN-IoT named)
- **Architecture/method:** SSGMHAN: contrastive learning + multi-head node-edge attention
- **Reported findings:** Beats unsupervised NID SOTA
- **Limitation / gap relation (reviewer):** Cloud-edge, not SDN.
- **Verification:** provided PDF + Crossref-verified metadata

## [22] Network topology security analysis and attack detection based on graph neural networks
- **Authors:** Yang, Zhenhua; Yang, Minghong; Yang, Qiwen
- **Year / venue:** 2026 — Discover Internet of Things
- **DOI:** 10.1007/s43926-025-00277-4
- **Dataset:** NSL-KDD, CICIDS2017
- **Architecture/method:** GNN-IDS with attention over topology
- **Reported findings:** Better precision/FPR than SOTA
- **Limitation / gap relation (reviewer):** Non-SDN datasets.
- **Verification:** provided PDF + Crossref-verified metadata

## [23] A hybrid intrusion detection model based on dynamic spatial-temporal graph neural network in in-vehicle networks
- **Authors:** Zhang, Jingkang; Fan, Xinjian; Zhao, Zhixin
- **Year / venue:** 2025 — Scientific Reports
- **DOI:** 10.1038/s41598-025-18401-3
- **Dataset:** In-vehicle network data
- **Architecture/method:** GCN-2-Former: dynamic graph + GCN + Transformer
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Different domain (IoV); design reference for dynamic graphs.
- **Verification:** provided PDF + Crossref-verified metadata

## [24] InSDN: A Novel SDN Intrusion Dataset
- **Authors:** Elsayed, Mahmoud Said; Le-Khac, Nhien-An; Jurcut, Anca D.
- **Year / venue:** 2020 — IEEE Access
- **DOI:** 10.1109/ACCESS.2020.3022633
- **Dataset:** InSDN (this paper introduces it)
- **Architecture/method:** Dataset: normal + DoS/DDoS/Probe/BFA/Web/BOTNET/U2R from SDN platform; 8 ML baselines
- **Reported findings:** n/a (dataset paper)
- **Limitation / gap relation (reviewer):** Lab-generated; each attack captured in separate sessions (verified here).
- **Verification:** provided PDF + Crossref-verified metadata

## [25] A cooperative DDoS attack detection scheme based on entropy and ensemble learning in SDN
- **Authors:** Yu, Shanshan; Zhang, Jicheng; Liu, Ju; Zhang, Xiaoqing; Li, Yafeng; Xu, Tianfeng
- **Year / venue:** 2021 — EURASIP Journal on Wireless Communications and Networking
- **DOI:** 10.1186/s13638-021-01957-9
- **Dataset:** Mininet/Ryu simulations
- **Architecture/method:** Cooperative entropy detection + ensemble learning
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Simulated data.
- **Verification:** provided PDF + Crossref-verified metadata

## [26] Machine-Learning-Enabled DDoS Attacks Detection in P4 Programmable Networks
- **Authors:** Musumeci, Francesco; Fidanci, Ali Can; Paolucci, Francesco; Cugini, Filippo; Tornatore, Massimo
- **Year / venue:** 2021 — Journal of Network and Systems Management
- **DOI:** 10.1007/s10922-021-09633-5
- **Dataset:** P4-based testbed, TCP SYN flood
- **Architecture/method:** Standalone vs Correlated DAD with ML in data plane
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** SYN-flood only.
- **Verification:** provided PDF + Crossref-verified metadata

## [27] A DDoS Detection Method Based on Feature Engineering and Machine Learning in Software-Defined Networks
- **Authors:** Liu, Zhenpeng; Wang, Yihang; Feng, Fan; Liu, Yifan; Li, Zelin; Shan, Yawei
- **Year / venue:** 2023 — Sensors
- **DOI:** 10.3390/s23136176
- **Dataset:** CSE-CIC-IDS2018
- **Architecture/method:** Binary grey wolf feature selection + RF/SVM/kNN/DT/XGBoost
- **Reported findings:** RF best
- **Limitation / gap relation (reviewer):** Non-SDN dataset; classical ML.
- **Verification:** provided PDF + Crossref-verified metadata

## [28] SAE-CNN-LSTM-based anomaly detection and mitigation framework for cloud-centric SDN environments
- **Authors:** Mehra, Ankush; Singh, Gurpreet; Almogren, Ahmad; Badotra, Sumit; Kant, Vishnu; Hussen, Seada; Rehman, Ateeq Ur
- **Year / venue:** 2026 — Journal of Cloud Computing
- **DOI:** 10.1186/s13677-026-00865-x
- **Dataset:** CIC-DDoS2019, UNSW-NB15 + Mininet/Ryu topologies
- **Architecture/method:** Sparse autoencoder + CNN-LSTM
- **Reported findings:** Acc 99.1%; FPR improved 30%; mitigation time -40%
- **Limitation / gap relation (reviewer):** Benchmark data not SDN-captured, combined with simulations.
- **Verification:** provided PDF + Crossref-verified metadata

## [29] Employing multi-format log analysis to detect Distributed Denial-of-Service (DDoS) attacks in Software-Defined Networks (SDN)
- **Authors:** Bhattacharya, Swarnajit; Nayek, Asit Kumar; Sen, Mrinmoy
- **Year / venue:** 2026 — Discover Networks
- **DOI:** 10.1007/s44354-026-00020-7
- **Dataset:** Simulated SDN
- **Architecture/method:** Entropy + KL-divergence on controller logs
- **Reported findings:** TPR 98.5% (SYN), 96.0% (IP/port rand.), FPR 1.5%, CPU 3.6%, latency 210 ms
- **Limitation / gap relation (reviewer):** Statistical, not DL.
- **Verification:** provided PDF + Crossref-verified metadata

## [30] In-depth analysis of DDoS anomaly detection in software-defined networks
- **Authors:** You, Zilin; Mai, Lifeng; Suo, Siliang; Lin, Qiaoling; Xiong, Zhentao
- **Year / venue:** 2026 — Journal on Wireless Communications and Networking
- **DOI:** 10.1186/s13638-026-02630-9
- **Dataset:** Simulation
- **Architecture/method:** DPAD (flow+host entropy) and lightweight statistical filtering
- **Reported findings:** Detection rate up to 0.97 moderate load
- **Limitation / gap relation (reviewer):** Simulation only; not DL.
- **Verification:** provided PDF + Crossref-verified metadata

## [31] Revisiting Deep Learning Models for Tabular Data
- **Authors:** Gorishniy, Yury; Rubachev, Ivan; Khrulkov, Valentin; Babenko, Artem
- **Year / venue:** 2021 — NeurIPS 2021 / arXiv:2106.11959
- **DOI:** arXiv:2106.11959
- **Dataset:** tabular benchmarks
- **Architecture/method:** FT-Transformer: feature tokenizer + Transformer + [CLS]
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** General tabular, not IDS. Reproduced here.
- **Verification:** known publication; arXiv id not re-verified in this session (no network PDF check)

## [32] KAN: Kolmogorov-Arnold Networks
- **Authors:** Liu, Ziming; Wang, Yixuan; Vaidya, Sachin; Ruehle, Fabian; Halverson, James; Soljacic, Marin; Hou, Thomas Y.; Tegmark, Max
- **Year / venue:** 2024 — arXiv:2404.19756
- **DOI:** arXiv:2404.19756
- **Dataset:** n/a
- **Architecture/method:** B-spline KAN layers
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** Original KAN; spline compute cost observed in this work (Trans-KAN slowest).
- **Verification:** known publication; arXiv id not re-verified in this session

## [33] TFKAN: Transformer based on Kolmogorov-Arnold Networks for Intrusion Detection in IoT environment
- **Authors:** Fares, Ibrahim Ahmed; Abd Elaziz, Mohamed; Aseeri, Ahmad O.; et al.
- **Year / venue:** 2025 — Egyptian Informatics Journal
- **DOI:** 10.1016/j.eij.2025.100666
- **Dataset:** IoT IDS data (see paper)
- **Architecture/method:** Transformer with KAN layers replacing MLP
- **Reported findings:** see paper
- **Limitation / gap relation (reviewer):** IoT, not SDN. DOI found via Crossref title search; full text not read here.
- **Verification:** Crossref title search (DOI and venue verified; abstract not read)

## [34] Research on deep learning-based network intrusion detection methods for smart ships (Transformer-KAN)
- **Authors:** Lu et al.
- **Year / venue:** 2025 — Brodogradnja 77(2)
- **DOI:** DOI not verified
- **Dataset:** smart-ship IDS data (see paper)
- **Architecture/method:** Transformer + KAN hybrid
- **Reported findings:** High binary and five-class accuracy reported (search snippet)
- **Limitation / gap relation (reviewer):** Found by web search only (https://brodogradnja.fsb.hr/vol-77-no-2-77205); bibliographic details/DOI NOT verified - do not cite before checking.
- **Verification:** web search snippet only
