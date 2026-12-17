import { useState } from "react";
import { post } from "../api"; import { useApi, Err, SEV } from "./common";
export default function Detection() {
  const [models] = useApi("/api/models"); const [file, setFile] = useState(null); const [prev, setPrev] = useState(null);
  const [model, setModel] = useState("HybridAttentionNet"); const [task, setTask] = useState("multiclass"); const [res, setRes] = useState(null); const [err, setErr] = useState(null); const [busy, setBusy] = useState(false);
  const form = () => { const f = new FormData(); f.append("file", file); f.append("model", model); f.append("task", task); return f; };
  const run = async (fn) => { setBusy(true); setErr(null); try { await fn(); } catch (e) { setErr(e.message); } setBusy(false); };
  return (<div className="space-y-4">
    <div className="card"><h3 className="font-medium">CSV upload — offline detection <span className="text-xs text-amber-300">(not real-time monitoring)</span></h3>
      <p className="my-2 text-xs text-slate-400">CSV must contain the InSDN/CICFlowMeter columns the models use{models ? ` (${models.required_features.length} features)` : ""}. GCTNetwork additionally needs <code>Src IP</code>, <code>Dst IP</code> (and <code>Timestamp</code>) to build the flow graph.</p>
      <div className="flex flex-wrap items-center gap-2"><input type="file" accept=".csv" onChange={(e) => { setFile(e.target.files[0]); setPrev(null); setRes(null); }} />
        <select className="input" value={model} onChange={(e) => setModel(e.target.value)}>{["HybridAttentionNet", "FT-Transformer", "GCTNetwork", "Trans-KAN", "all"].map((m) => <option key={m}>{m}</option>)}</select>
        <select className="input" value={task} onChange={(e) => setTask(e.target.value)}><option>multiclass</option><option>binary</option></select>
        <button className="btn" disabled={!file || busy} onClick={() => run(async () => setPrev(await post("/api/upload/preview", (() => { const f = new FormData(); f.append("file", file); return f; })(), true)))}>Preview &amp; validate</button>
        <button className="btn" disabled={!file || busy || (prev && !prev.validation.ok)} onClick={() => run(async () => setRes(await post("/api/predict/batch", form(), true)))}>{model === "all" ? "Compare all models" : "Run detection"}</button></div></div>
    <Err e={err} />
    {prev && <div className="card"><h3 className="font-medium">Validation</h3><p className={prev.validation.ok ? "text-emerald-400" : "text-red-400"}>{prev.validation.ok ? "✔ all required features present" : `✖ missing: ${prev.validation.missing.join(", ")}`}</p>
      <p className="text-xs text-slate-400">rows previewed: {prev.validation.n_rows} · graph columns: {String(prev.validation.has_graph_columns)} · ignored identifier columns: {prev.validation.identifier_columns_ignored.join(", ") || "none"}</p>
      <div className="mt-2 overflow-auto"><table className="text-xs"><thead><tr>{Object.keys(prev.preview[0] || {}).slice(0, 12).map((k) => <th key={k}>{k}</th>)}</tr></thead><tbody>{prev.preview.slice(0, 6).map((r, i) => <tr key={i} className="border-t border-slate-800">{Object.values(r).slice(0, 12).map((v, j) => <td key={j}>{String(v).slice(0, 14)}</td>)}</tr>)}</tbody></table></div></div>}
    {res && <div className="space-y-3"><p className="text-xs text-slate-400">{res.mode}</p>
      {Object.entries(res.results).map(([n, r]) => <div key={n} className="card"><h3 className="font-medium">{n}</h3>{r.skipped ? <p className="text-amber-300">skipped: {r.skipped}</p> : <>
        <p className="text-sm">{r.n_flows} flows · <b className="text-red-400">{r.n_attacks} malicious</b> · mean confidence {r.mean_confidence.toFixed(3)}</p>
        <p className="text-xs text-slate-400">{Object.entries(r.class_counts).map(([k, v]) => `${k}: ${v}`).join(" · ")}</p>
        <div className="mt-2 max-h-56 overflow-auto"><table className="w-full text-xs"><thead><tr><th>row</th><th>label</th><th>confidence</th><th>severity</th></tr></thead><tbody>{r.sample.map((s) => <tr key={s.row} className="border-t border-slate-800"><td>{s.row}</td><td>{s.label}</td><td>{s.confidence}</td><td className={SEV[s.severity]}>{s.severity}</td></tr>)}</tbody></table></div></>}</div>)}</div>}
  </div>);
}
