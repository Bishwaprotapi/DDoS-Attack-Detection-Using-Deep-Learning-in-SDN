import { useApi, Err, SEV } from "./common";
export default function Threats() {
  const [h, e] = useApi("/api/history?limit=300&only_attacks=true"); const [live] = useApi("/api/live/status");
  if (e) return <Err e={e} />; if (!h) return <div>Loading…</div>;
  return (<div className="space-y-4"><div className="card text-sm text-amber-200">{live?.detail}</div>
    <div className="card"><h3 className="mb-2 font-medium">Detection alerts (offline detections, newest first)</h3><div className="max-h-[32rem] overflow-auto"><table className="w-full text-sm"><thead><tr><th>Timestamp (UTC)</th><th>Model</th><th>Category</th><th>Severity</th><th>Confidence</th><th>Batch</th></tr></thead><tbody>
      {h.predictions.map((p) => <tr key={p.id} className="border-t border-slate-800"><td>{p.timestamp.slice(0, 19)}</td><td>{p.model}</td><td>{p.label}</td><td className={SEV[p.severity]}>{p.severity}</td><td>{p.confidence}</td><td>#{p.batch_id}</td></tr>)}</tbody></table></div>
      <p className="mt-2 text-xs text-slate-500">Severity is a rule-based mapping from predicted category (DDoS→critical, DoS/BOTNET/U2R→high, BFA/Web→medium, Probe→low), not a learned risk score.</p></div></div>);
}
