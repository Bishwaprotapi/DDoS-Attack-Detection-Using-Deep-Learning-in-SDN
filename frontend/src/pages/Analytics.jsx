import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, BarChart, Bar, CartesianGrid } from "recharts";
import { useApi, Err, COLORS, fmt } from "./common";
const MODELS = ["HybridAttentionNet", "FT-Transformer", "GCTNetwork", "Trans-KAN"];
export default function Analytics() {
  const [b, e] = useApi("/api/metrics"); if (e) return <Err e={e} />; if (!b) return <div>Loading…</div>;
  const roc = MODELS.map((m) => b.models[`${m}|binary`]).filter(Boolean);
  const merge = (key, x, y) => { const rows = {}; MODELS.forEach((m, i) => { const r = b.models[`${m}|binary`]?.[key]; if (!r) return; r[x].forEach((xv, k) => { const bucket = (rows[xv] ||= { x: xv }); bucket[m] = r[y][k]; }); }); return Object.values(rows).sort((a, c) => a.x - c.x); };
  const cm = b.models["HybridAttentionNet|multiclass"]?.confusion_matrix; const classes = b.classes;
  const fi = b.feature_importance_permutation ? Object.entries(b.feature_importance_permutation).map(([name, value]) => ({ name, value })) : [];
  return (<div className="space-y-4">
    {b.mode !== "full" && <Err e="These metrics come from a SMOKE run — not research results." />}
    <div className="card overflow-auto"><h3 className="mb-2 font-medium">Model comparison (independent test split)</h3><table className="w-full text-sm"><thead><tr>{Object.keys(b.comparison[0]).map((k) => <th key={k}>{k}</th>)}</tr></thead><tbody>{b.comparison.map((r, i) => <tr key={i} className="border-t border-slate-800">{Object.values(r).map((v, j) => <td key={j}>{fmt(v)}</td>)}</tr>)}</tbody></table></div>
    <div className="grid gap-4 md:grid-cols-2">
      <div className="card"><h3 className="mb-2 font-medium">ROC (binary)</h3><ResponsiveContainer height={280}><LineChart data={merge("roc", "fpr", "tpr")}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="x" type="number" domain={[0, 0.2]} stroke="#94a3b8" /><YAxis domain={[0.8, 1]} stroke="#94a3b8" /><Tooltip /><Legend />{MODELS.map((m, i) => <Line key={m} dataKey={m} dot={false} stroke={COLORS[i]} connectNulls />)}</LineChart></ResponsiveContainer></div>
      <div className="card"><h3 className="mb-2 font-medium">Precision–Recall (binary)</h3><ResponsiveContainer height={280}><LineChart data={merge("pr", "recall", "precision")}><CartesianGrid stroke="#1e293b" /><XAxis dataKey="x" type="number" domain={[0.8, 1]} stroke="#94a3b8" /><YAxis domain={[0.8, 1]} stroke="#94a3b8" /><Tooltip /><Legend />{MODELS.map((m, i) => <Line key={m} dataKey={m} dot={false} stroke={COLORS[i]} connectNulls />)}</LineChart></ResponsiveContainer></div></div>
    {cm && <div className="card overflow-auto"><h3 className="mb-2 font-medium">Confusion matrix — HybridAttentionNet (multiclass, rows = true)</h3><table className="text-xs"><thead><tr><th></th>{classes.map((c) => <th key={c}>{c}</th>)}</tr></thead><tbody>{cm.map((r, i) => { const s = r.reduce((a, c) => a + c, 0) || 1; return <tr key={i}><th>{classes[i]}</th>{r.map((v, j) => <td key={j} style={{ background: `rgba(34,211,238,${(v / s) * 0.8})` }}>{v}</td>)}</tr>; })}</tbody></table></div>}
    <div className="card"><h3 className="mb-2 font-medium">Feature importance (permutation, macro-F1 drop)</h3><ResponsiveContainer height={320}><BarChart data={fi} layout="vertical"><XAxis type="number" stroke="#94a3b8" /><YAxis type="category" dataKey="name" width={150} stroke="#94a3b8" tick={{ fontSize: 10 }} /><Tooltip /><Bar dataKey="value" fill="#22d3ee" /></BarChart></ResponsiveContainer></div>
  </div>);
}
