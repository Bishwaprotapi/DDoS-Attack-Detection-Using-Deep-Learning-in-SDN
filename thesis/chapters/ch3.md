# Chapter 3: Research Methodology
## 3.1 Research Design
A quantitative, experimental design with one preprocessing pipeline, one split, and one training protocol shared by all models. Experiments: (i) binary and multiclass detection with three seeds, (ii) baselines, (iii) statistical analysis, (iv) ablation, (v) cross-capture generalisation, (vi) feature-level robustness, (vii) efficiency, (viii) explainability. Every number in Chapter 4 is produced by the notebook `SDN_DDoS_Detection_Deep_Learning_Bishwaprotap_Ray.ipynb`.
## 3.2 Proposed Framework
Flow records → cleaning and de-duplication → session-blocked chronological split → train-only feature filtering/scaling → (a) tabular tensors for HybridAttentionNet, FT-Transformer, Trans-KAN and baselines, (b) per-session flow graphs for GCTNetwork → training with validation-based early stopping → one evaluation on the test split → exported artifacts used by the web application.
[[figure:arch_hybrid_attention.png|HybridAttentionNet (project-defined)]]
## 3.3 Dataset Description
InSDN [elsayed2020insdn] comprises three CSV files with 84 columns produced by CICFlowMeter: `Normal_data.csv` (68,424 flows), `OVS.csv` (138,722) and `metasploitable-2.csv` (136,743), for 343,889 flows. Classes: Normal, DoS, DDoS, Probe, BFA, Web-Attack, BOTNET, U2R. It is a lab dataset generated on an SDN testbed and is not Bangladesh-specific. Other candidate datasets (CIC-DDoS2019, HLD-DDoSDN, the Ahuja Mininet/Ryu dataset) use different feature definitions and were not combined with InSDN (see `research/dataset_investigation.md`).
## 3.4 Data Preprocessing
The audit (Section 4.2) motivates the following. (1) Class labels are stripped of whitespace. (2) Identifier columns (Flow ID, source/destination IP, ports, timestamp) are never tabular features: DDoS flows carry almost one unique spoofed source IP per flow, so IPs would reveal the label. (3) `inf` is replaced and negative values (CICFlowMeter sentinels in duration, IAT and window columns) are clipped to zero. (4) Rows with identical feature vectors and label are removed before splitting. (5) Constant columns and, within the training split only, one column of every pair with |r| > 0.95 are removed. (6) Remaining features are clipped at the training 99.9th percentile, transformed with log(1+x) and standardised using training statistics.
## 3.5 Feature Engineering
No new handcrafted ratios were added; the transformation is monotone and label-free. For GCTNetwork, node features are label-free aggregates (mean and max of incident edge features, and log in/out degree) computed per snapshot; edge features are the same standardised flow features used by the tabular models (ports excluded).
## 3.6 Model Architectures
Details, provenance and adaptations are in `research/model_provenance.md` and the notebook (Sections 16–19).
**HybridAttentionNet** (project-defined): MLP, 1D-CNN and BiLSTM branches over the standardised feature vector, additive attention over BiLSTM states, and per-sample adaptive gating of the three branch embeddings. The CNN and BiLSTM operate along the feature axis: rows are independent flows, so no temporal structure is implied.
**FT-Transformer** [gorishniy2021revisiting]: feature tokenizer, [CLS] token, pre-norm Transformer blocks with ReGLU feed-forward layers.
**GCTNetwork** [kalafy2025dynamic]: hosts as nodes, flows as directed edges; two gated convolutional temporal layers with edge-conditioned attention, an edge-aware LSTM that carries node states across four consecutive snapshots of 64 flows, a graph-attention layer and an edge classifier. Official code was not available; the model was reproduced from the text, with reduced width.
**Trans-KAN** (adaptation): Transformer with Kolmogorov–Arnold layers as feed-forward blocks and as classification head, following the idea of TFKAN [fares2025tfkan] and Transformer-KAN [lu2025transformerkan] and the KAN layer of [liu2024kan]; the original hyper-parameters were not verified.
## 3.7 Mathematical Formulation
Standardisation: 
$$ \tilde{x}_j = \frac{\log(1+\min(\max(x_j,0),q_{0.999,j})) - \mu_j}{\sigma_j} \quad (3.1) $$
Self-attention used by FT-Transformer and Trans-KAN: 
$$ \mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}}\right)V \quad (3.2) $$
Feature tokenizer: 
$$ t_j = \tilde{x}_j W_j + b_j,\quad j=1..F \quad (3.3) $$
HybridAttentionNet attention and fusion: 
$$ \alpha_j=\mathrm{softmax}_j\big(v^{\top}\tanh(W o_j)\big),\; c=\sum_j \alpha_j o_j,\qquad g=\mathrm{softmax}\big(W_g[h_{mlp}\Vert h_{cnn}\Vert h_{rnn}]\big),\; f=\sum_b g_b h_b \quad (3.4) $$
KAN layer: 
$$ y_o=\sum_i\Big[w^{b}_{oi}\,\mathrm{SiLU}(x_i)+s_{oi}\sum_k c_{oik}\,B_k(x_i)\Big] \quad (3.5) $$
GCT layer (gated update) and edge-conditioned attention: 
$$ \alpha_{uv}=\mathrm{softmax}_{u\in\mathcal N(v)}\,\mathrm{LeakyReLU}\big(a^{\top}[Wh_u\Vert Wh_v\Vert W_e e_{uv}]\big),\quad h_v'=\mathrm{ReLU}\big(g\odot\tanh(U[h_v\Vert m_v])+(1-g)\odot h_v\big) \quad (3.6) $$
Class-weighted cross-entropy with weights $w_c\propto n_c^{-1/2}$ (normalised to mean 1): 
$$ \mathcal L=-\frac1N\sum_i w_{y_i}\log p_\theta(y_i\mid x_i) \quad (3.7) $$
## 3.8 Training Procedure
AdamW (weight decay 1e-4), ReduceLROnPlateau on validation macro-F1, early stopping (patience 4, at most 14 epochs), best-validation checkpoint, gradient clipping at 5, √-inverse-frequency class weights. Tabular models train on a class-capped subset of the training split (at most 10,000 flows per class); GCTNetwork trains on all training flows through its graph chunks with the same class weights formula. Seeds 0, 1, 2. The test split is used once per final model.
## 3.9 Hyperparameter Configuration
For each deep architecture three configurations were compared for five epochs on validation macro-F1 (multiclass, one seed); the best was used for all final runs (Table 4.2). This is a deliberately small search; larger searches could change the ranking.
## 3.10 Evaluation Metrics
Accuracy, balanced accuracy, macro/weighted precision, recall and F1, Matthews correlation coefficient, ROC-AUC and PR-AUC (one-vs-rest macro for multiclass), and false-positive/negative rates for binary detection. Because classes are strongly imbalanced, macro-F1 and MCC are emphasised over accuracy.
## 3.11 Experimental Environment
Windows 11, Intel Core i7-1185G7 (4 cores), 16 GB RAM, no CUDA GPU, Python 3.14, PyTorch 2.13 (CPU). The exact versions are saved in `results/metrics/environment.json`.
## 3.12 Statistical Methodology
Mean ± SD and 95 % t-intervals across seeds; exact McNemar tests on paired test-flow correctness between model pairs with Holm correction; bootstrap 95 % intervals on test macro-F1; Cohen's d across seeds as an indicative effect size. With three seeds, seed-based inference has low power; McNemar compares single trained models on identical test flows and does not capture training-set variability.
## 3.13 Bangladesh-Contextualized Simulation
No authentic public Bangladeshi ISP/SDN flow dataset was found (the Bangladesh-linked BUET-DDoS2020 is lab-generated and not SDN). A Mininet/OVS/Ryu simulation with three assumed condition profiles was **prepared but not executed** (it needs Linux). What is reported is an offline profile-based perturbation study whose parameters are **assumptions, not measurements**.
## 3.14 Chapter Summary
The methodology controls duplicate, identifier, session and preprocessing leakage and applies one protocol to all models. The next chapter reports what was actually measured.
