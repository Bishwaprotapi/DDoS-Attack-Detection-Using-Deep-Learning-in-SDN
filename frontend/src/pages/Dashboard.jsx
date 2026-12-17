import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, BarChart, Bar, XAxis, YAxis } from "recharts";
import { useApi, Err, Stat, COLORS, SEV } from "./common";
export default function Dashboard() {
  const [d, e] = useApi("/api/dashboard"); const [m] = useApi("/api/models");
  if (e) return <Err e={e + " — is the backend running on :8000?"} />; if (!d) return <div>Loading…</div>;
  const labels = Object.entries(d.by_label).map(([name, value]) => ({ name, value }));
  return (<div className="space-y-4">
    <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
      <Stat label="Analyzed flows" value={d.total_flows.toLocaleString()} sub={`${d.batches} batches`} /><Stat label="Normal" value={d.normal.toLocaleString()} />
      <Stat label="Malicious" value={d.malicious.toLocaleString()} sub={d.total_flows ? `${(100 * d.malicious / d.total_flows).toFixed(1)} % of flows` : ""} />
      <Stat label="Models loaded" value={d.models.filter((x) => x.loaded).length + " / " + d.models.length} /><Stat label="Live SDN" value={d.live_sdn_enabled ? "enabled" : "disabled"} sub="offline CSV only" /></div>
    <div className="grid gap-4 md:grid-cols-2">
      <div className="card"><h3 className="mb-2 font-medium">Traffic distribution (predicted)</h3><ResponsiveContainer height={260}><PieChart><Pie data={labels} dataKey="value" nameKey="name" outerRadius={90} label>{labels.map((_, i) => <Cell key={i} fill={COLORS[i % 8]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer></div>
      <div className="card"><h3 className="mb-2 font-medium">Alerts by severity</h3><ResponsiveContainer height={260}><BarChart data={Object.entries(d.by_severity).map(([name, value]) => ({ name, value }))}><XAxis dataKey="name" stroke="#94a3b8" /><YAxis stroke="#94a3b8" /><Tooltip /><Bar dataKey="value" fill="#22d3ee" /></BarChart></ResponsiveContainer></div></div>
    <div className="card"><h3 className="mb-2 font-medium">Recent alerts</h3><table className="w-full text-sm"><thead><tr><th>Time</th><th>Model</th><th>Category</th><th>Severity</th><th>Confidence</th></tr></thead><tbody>
      {d.recent_alerts.map((a, i) => <tr key={i} className="border-t border-slate-800"><td>{a.timestamp.slice(0, 19)}</td><td>{a.model}</td><td>{a.category}</td><td className={SEV[a.severity]}>{a.severity}</td><td>{a.confidence}</td></tr>)}
      {!d.recent_alerts.length && <tr><td colSpan="5" className="text-slate-500">No alerts yet — run a detection.</td></tr>}</tbody></table></div>
    <div className="card"><h3 className="mb-2 font-medium">Model status</h3><div className="flex flex-wrap gap-2">{(m?.models || []).map((x, i) => <span key={i} className="rounded bg-slate-800 px-2 py-1 text-xs">{x.name} · {x.task} · {x.params.toLocaleString()} params {x.mode === "smoke" && <b className="text-amber-300">(SMOKE weights — not research results)</b>}</span>)}</div></div>
  </div>);
}
