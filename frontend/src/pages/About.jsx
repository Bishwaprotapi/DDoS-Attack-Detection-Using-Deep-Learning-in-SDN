export default function About() {
  return (<div className="card space-y-3 text-sm leading-relaxed"><h2 className="text-lg font-semibold text-cyan-400">DDoS Attack Detection Using Deep Learning in SDN</h2>
    <p><b>Objectives.</b> Compare four deep architectures (HybridAttentionNet, FT-Transformer, GCTNetwork, Trans-KAN) for DDoS/intrusion detection in SDN under a leakage-controlled protocol; evaluate generalisation, robustness, efficiency and explainability.</p>
    <p><b>Dataset.</b> InSDN (Elsayed et al., IEEE Access 2020): Normal, DoS, DDoS, Probe, BFA, Web-Attack, BOTNET, U2R flows from an SDN testbed. Lab-generated; not Bangladesh-specific.</p>
    <p><b>Models.</b> HybridAttentionNet (project-defined CNN/BiLSTM/MLP + attention + gated fusion) · FT-Transformer (Gorishniy et al. 2021) · GCTNetwork (Kalafy et al. 2026, graph + edge-aware LSTM + GAT) · Trans-KAN (Transformer with Kolmogorov–Arnold layers, adaptation).</p>
    <p><b>Methodology.</b> Identifier removal, de-duplication, chronological session-blocked 70/15/15 split, train-only preprocessing, multi-seed training, McNemar/bootstrap statistics, ablation, cross-capture and perturbation robustness tests.</p>
    <p><b>Stack.</b> React · Tailwind · Recharts · FastAPI · PyTorch · SQLite (PostgreSQL-ready via DATABASE_URL).</p>
    <p className="rounded bg-amber-900/40 p-2 text-amber-200">This system performs <b>offline CSV detection</b>. Live SDN flow detection is disabled and requires an authorised isolated lab plus a feature-compatible flow exporter.</p></div>);
}
