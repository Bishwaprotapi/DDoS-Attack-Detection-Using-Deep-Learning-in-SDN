import { useEffect, useState } from "react";
import { get } from "../api";
export const COLORS = ["#22d3ee", "#f472b6", "#a3e635", "#fbbf24", "#818cf8", "#fb7185", "#34d399", "#c084fc"];
export const SEV = { critical: "text-red-400", high: "text-orange-400", medium: "text-yellow-300", low: "text-sky-300", none: "text-slate-400" };
export function useApi(path, deps = []) {
  const [data, setData] = useState(null); const [err, setErr] = useState(null);
  useEffect(() => { setData(null); setErr(null); get(path).then(setData).catch((e) => setErr(e.message)); }, deps); // eslint-disable-line
  return [data, err];
}
export const Err = ({ e }) => e ? <div className="card border-red-700 text-red-300">⚠ {e}</div> : null;
export const Stat = ({ label, value, sub }) => <div className="card"><div className="text-xs uppercase text-slate-400">{label}</div><div className="text-2xl font-semibold">{value}</div>{sub && <div className="text-xs text-slate-500">{sub}</div>}</div>;
export const fmt = (v, d = 4) => typeof v === "number" ? v.toFixed(d) : v ?? "—";
