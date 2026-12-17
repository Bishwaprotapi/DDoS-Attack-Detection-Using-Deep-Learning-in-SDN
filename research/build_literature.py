"""Builds literature_review.{xlsx,md}, research_matrix.csv, references.bib from Crossref-verified metadata
(fetch_crossref.py) + manual annotations written from each paper's abstract/text. Nothing here is invented:
fields not stated in the abstract are left as 'not extracted'."""
import json, re, sys, pandas as pd, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; cr = json.load(open(sys.argv[1], encoding="utf8"))
N = "not extracted"
A = {  # id: (topic, dataset, architecture/method, metrics+reported findings, reviewer-assessed limitation / relation to gap)
1: ("GNN for SDN DDoS", "'SDN Dataset' (paper also discusses InSDN)", "GCTNetwork: Gated Conv. Temporal layers + Edge-Aware LSTM + GAT, edge classification", "Acc 94.08%, F1 93.27%, False Alarm Index 0.06 (paper abstract)", "Graph nodes built from IP/port identifiers; no cross-dataset or perturbation test in abstract. Model reproduced in this work."),
2: ("DL DDoS SDN", "SDN/DDoS benchmarks (CICIDS2017, NSL-KDD, CICDDoS2019 mentioned)", "AECE: attention-enhanced DNN with F-balanced cross-entropy loss", "Targets false-positive/negative reduction (abstract)", "Single-dataset evaluations typical; robustness not in abstract."),
3: ("ML DDoS SDN", "Own SDN testbed (Ryu + Open vSwitch) dataset", "Hybrid RF + XGBoost with OpenFlow flow/port statistics features", "Acc 99.36%", "Tree ensemble, lab-collected data; no cross-environment test in abstract."),
4: ("Entropy+ML SDN", "CIC-IDS2017, CSE-CIC-2018, CICDDoS2019", "Entropy detection + k-means clustering", "Effective for sudden/rapid attacks (abstract)", "Not deep learning; datasets are not SDN-captured."),
5: ("CNN DDoS SDN", "Mininet/Ryu experiments; InSDN & CIC-DDoS2019 mentioned in text", "Two-stage: port-statistics coarse detection + multi-dimensional deep conv. classifier (wavelet+CNN) + attack tracing", "Fast, low statistics overhead (abstract)", "Exact numeric results not extracted."),
6: ("Hybrid CNN-GRU", "SDN traffic dataset (SMOTE-balanced 24,500 samples)", "MLP, 1D-CNN, LSTM, GRU, RNN vs proposed CNN-GRU, binary", "Binary classification; metrics see paper", "SMOTE before/after split handling and feature-axis 'temporal' reshaping are risks (reviewer note); binary only."),
7: ("Transformer/CNN-LSTM on InSDN", "InSDN", "Hybrid CNN-LSTM vs Transformer encoder", "Transformer with 48 features best (abstract); acc/prec/rec/F1", "Evaluation split/leakage handling not stated in abstract."),
8: ("GNN ensemble DDoS", "CICIDS2017, UNSW-NB15 (text)", "FTG-Net-E hierarchical GNN ensemble", "see paper", "Not SDN-specific datasets."),
9: ("Hybrid DL SDN", "Two datasets (CIC-DDoS2019 etc. mentioned)", "Hybrid of three deep-learning algorithms", "Acc 99.81% and 99.88% on two datasets", "Near-ceiling accuracies; duplicate/leakage handling not stated."),
10: ("DeepIDS SDN", "NSL-KDD", "DNN and GRU-RNN inside SDN controller", "Acc 80.7% (DNN), 90% (GRU-RNN); throughput/latency/resource tests", "Outdated non-SDN dataset (NSL-KDD); includes useful resource-utilisation evaluation."),
11: ("RNN DDoS SDN controller", "Benchmark dataset (UNSW-NB15 mentioned)", "Cross-feature selection + RNN", "Avg acc 94.186%, prec 92.146%, FPR 8.114%, F1 94.276%", "Relatively high FPR; non-SDN-native data (author's own stated motivation)."),
12: ("Systematic review", "70 primary studies (2014-2022)", "SLR on ML/DL SDN-DDoS detection", "Private synthetic and unrealistic datasets most common", "Supports the dataset-realism/generalisation gap."),
13: ("Transformer NIDS", "NSL-KDD (text)", "Transformer-based NIDS for cloud", "Acc >93%, comparable to CNN-LSTM", "Old dataset; no SDN."),
14: ("KAN IDS", "CICIoT2023, CICIoMT2024", "Convolutional KAN (CKAN) with attention", "Interpretable, compact (abstract)", "IoT data; not SDN; KAN-in-SDN unexplored there."),
15: ("Transformer DDoS", "CIC-DDoS2019 (reconstructed)", "Transformer modelling temporal/behavioural patterns", "Acc 99.9%, P/R/F1 100%", "Perfect scores on a reconstructed dataset suggest ceiling/leakage risk (reviewer note)."),
16: ("Transformer transfer learning", "NSL-KDD, CICIDS2017, UNSW-NB15 (text)", "IDS-INT: transformer transfer learning + SMOTE + CNN-LSTM", "see paper", "Oversampling on imbalance; non-SDN."),
17: ("Multi-scale Transformer", "NSL-KDD, CIC-DDoS2019, UNSW-NB15", "IDS-MTran multi-scale transformer", "Acc >99% on all three", "No SDN-specific dataset; no cross-dataset shown in abstract."),
18: ("Low-rate DDoS CNN-BiLSTM", "ISCX-2016-SlowDoS", "MSCBL-ADN: multi-scale CNN + BiLSTM + arbitration + dense", "see paper", "Low-rate focus; not SDN."),
19: ("Robust GNN DDoS", "CIC-IDS2017, BoT-IoT", "GNN + adversarial training (min-max) + proximal optimisation", "Outperforms CNN/LSTM/GNN baselines", "Robustness to adversarial perturbation; not SDN."),
20: ("GNN ensemble DDoS", "UNSW-NB15, CICIDS2017, CICDDoS2019", "Multi-scale GNN ensemble (macro/micro)", "Better acc/recall than ML/DL baselines; high- and low-rate DDoS", "Non-SDN datasets."),
21: ("Self-supervised GNN NIDS", "three benchmarks (Bot-IoT, ToN-IoT named)", "SSGMHAN: contrastive learning + multi-head node-edge attention", "Beats unsupervised NID SOTA", "Cloud-edge, not SDN."),
22: ("GNN topology IDS", "NSL-KDD, CICIDS2017", "GNN-IDS with attention over topology", "Better precision/FPR than SOTA", "Non-SDN datasets."),
23: ("ST-GNN + Transformer", "In-vehicle network data", "GCN-2-Former: dynamic graph + GCN + Transformer", "see paper", "Different domain (IoV); design reference for dynamic graphs."),
24: ("SDN dataset", "InSDN (this paper introduces it)", "Dataset: normal + DoS/DDoS/Probe/BFA/Web/BOTNET/U2R from SDN platform; 8 ML baselines", "n/a (dataset paper)", "Lab-generated; each attack captured in separate sessions (verified here)."),
25: ("Entropy+ensemble SDN", "Mininet/Ryu simulations", "Cooperative entropy detection + ensemble learning", "see paper", "Simulated data."),
26: ("P4 ML DDoS", "P4-based testbed, TCP SYN flood", "Standalone vs Correlated DAD with ML in data plane", "see paper", "SYN-flood only."),
27: ("FE+ML SDN", "CSE-CIC-IDS2018", "Binary grey wolf feature selection + RF/SVM/kNN/DT/XGBoost", "RF best", "Non-SDN dataset; classical ML."),
28: ("SAE-CNN-LSTM SDN", "CIC-DDoS2019, UNSW-NB15 + Mininet/Ryu topologies", "Sparse autoencoder + CNN-LSTM", "Acc 99.1%; FPR improved 30%; mitigation time -40%", "Benchmark data not SDN-captured, combined with simulations."),
29: ("Log-analysis entropy/KL SDN", "Simulated SDN", "Entropy + KL-divergence on controller logs", "TPR 98.5% (SYN), 96.0% (IP/port rand.), FPR 1.5%, CPU 3.6%, latency 210 ms", "Statistical, not DL."),
30: ("Statistical SDN detection", "Simulation", "DPAD (flow+host entropy) and lightweight statistical filtering", "Detection rate up to 0.97 moderate load", "Simulation only; not DL."),
}
rows = []
for i in range(1, 31):
    c = cr[str(i)]; t = A[i]
    key = re.sub(r"\W", "", c["authors"][0].split(",")[0].lower()) + str(c["year"]) + re.sub(r"\W", "", c["title"].split()[0].lower())
    rows.append(dict(id=i, key=key, title=c["title"], authors="; ".join(c["authors"]), year=c["year"], venue=c["journal"], doi=c["doi"], topic=t[0], dataset=t[1], architecture=t[2], metrics_findings=t[3], limitation_reviewer_assessment=t[4], source="provided PDF + Crossref-verified metadata"))
# additional verified sources (architectures reproduced / adapted)
extra = [
 dict(id=31, key="gorishniy2021revisiting", title="Revisiting Deep Learning Models for Tabular Data", authors="Gorishniy, Yury; Rubachev, Ivan; Khrulkov, Valentin; Babenko, Artem", year=2021, venue="NeurIPS 2021 / arXiv:2106.11959", doi="arXiv:2106.11959", topic="FT-Transformer", dataset="tabular benchmarks", architecture="FT-Transformer: feature tokenizer + Transformer + [CLS]", metrics_findings="see paper", limitation_reviewer_assessment="General tabular, not IDS. Reproduced here.", source="known publication; arXiv id not re-verified in this session (no network PDF check)"),
 dict(id=32, key="liu2024kan", title="KAN: Kolmogorov-Arnold Networks", authors="Liu, Ziming; Wang, Yixuan; Vaidya, Sachin; Ruehle, Fabian; Halverson, James; Soljacic, Marin; Hou, Thomas Y.; Tegmark, Max", year=2024, venue="arXiv:2404.19756", doi="arXiv:2404.19756", topic="KAN", dataset="n/a", architecture="B-spline KAN layers", metrics_findings="see paper", limitation_reviewer_assessment="Original KAN; spline compute cost observed in this work (Trans-KAN slowest).", source="known publication; arXiv id not re-verified in this session"),
 dict(id=33, key="fares2025tfkan", title="TFKAN: Transformer based on Kolmogorov-Arnold Networks for Intrusion Detection in IoT environment", authors="Fares, Ibrahim Ahmed; Abd Elaziz, Mohamed; Aseeri, Ahmad O.; et al.", year=2025, venue="Egyptian Informatics Journal", doi="10.1016/j.eij.2025.100666", topic="Transformer+KAN IDS", dataset="IoT IDS data (see paper)", architecture="Transformer with KAN layers replacing MLP", metrics_findings="see paper", limitation_reviewer_assessment="IoT, not SDN. DOI found via Crossref title search; full text not read here.", source="Crossref title search (DOI and venue verified; abstract not read)"),
 dict(id=34, key="lu2025transformerkan", title="Research on deep learning-based network intrusion detection methods for smart ships (Transformer-KAN)", authors="Lu et al.", year=2025, venue="Brodogradnja 77(2)", doi="DOI not verified", topic="Transformer+KAN IDS", dataset="smart-ship IDS data (see paper)", architecture="Transformer + KAN hybrid", metrics_findings="High binary and five-class accuracy reported (search snippet)", limitation_reviewer_assessment="Found by web search only (https://brodogradnja.fsb.hr/vol-77-no-2-77205); bibliographic details/DOI NOT verified - do not cite before checking.", source="web search snippet only"),
]
df = pd.DataFrame(rows + extra)
with pd.ExcelWriter(R / "research/literature_review.xlsx") as w:
    df.to_excel(w, sheet_name="literature", index=False)
    pd.DataFrame({"note": ["Entries 1-30: provided PDFs in 'Refernce Paper/', metadata verified against Crossref via DOI printed in each PDF.", "Entries 31-34: additional sources; see 'source' column for verification level.", "TARGET NOT MET: the brief asks for ~60-100 verified references; only 34 are recorded. Remaining search (IEEE Xplore, ScienceDirect, ACM, Scopus, WoS) was not performed in this environment."]}).to_excel(w, sheet_name="README", index=False)
df.drop(columns=["authors"]).to_csv(R / "research/research_matrix.csv", index=False)
md = ["# Literature Review Table", "", "*34 recorded sources (30 provided PDFs verified through Crossref; 4 additional). **Target of 60–100 not met** — see README sheet in the xlsx. Limitation column is the reviewer's assessment, not a claim by the authors.*", ""]
for _, r in df.iterrows():
    md += [f"## [{r.id}] {r.title}", f"- **Authors:** {r.authors}", f"- **Year / venue:** {r.year} — {r.venue}", f"- **DOI:** {r.doi}", f"- **Dataset:** {r.dataset}", f"- **Architecture/method:** {r.architecture}", f"- **Reported findings:** {r.metrics_findings}", f"- **Limitation / gap relation (reviewer):** {r.limitation_reviewer_assessment}", f"- **Verification:** {r.source}", ""]
(R / "research/literature_review.md").write_text("\n".join(md), encoding="utf8")
def bib(r):
    typ = "article" if r.venue and not r.venue.startswith("arXiv") and "NeurIPS" not in r.venue else "misc"
    au = " and ".join(r.authors.replace("; et al.", "").split("; ")) if "et al." not in r.authors else r.authors.replace("; et al.", " and others")
    f = f"  title = {{{{{r.title}}}}},\n  author = {{{au}}},\n  year = {{{r.year}}},\n"
    f += (f"  journal = {{{r.venue}}},\n" if typ == "article" else f"  howpublished = {{{r.venue}}},\n")
    if str(r.doi).startswith("10."): f += f"  doi = {{{r.doi}}},\n"
    else: f += f"  note = {{{r.doi}}},\n"
    return f"@{typ}{{{r.key},\n{f}}}\n"
bibtxt = "% Generated by research/build_literature.py. Entries 1-30 verified against Crossref; see literature_review.xlsx 'source' column for 31-34.\n" + "\n".join(bib(r) for r in df.itertuples())
(R / "references.bib").write_text(bibtxt, encoding="utf8"); (R / "publication").mkdir(exist_ok=True); (R / "publication/references.bib").write_text(bibtxt, encoding="utf8")
print(len(df), "entries")
