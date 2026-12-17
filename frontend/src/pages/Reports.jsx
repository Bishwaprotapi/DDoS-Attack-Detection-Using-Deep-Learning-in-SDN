import { API } from "../api";
export default function Reports() {
  const L = ({ href, children }) => <a className="btn inline-block" href={API + href}>{children}</a>;
  return (<div className="card space-y-3"><h3 className="font-medium">Reports</h3>
    <div className="flex flex-wrap gap-2"><L href="/api/reports/export?format=csv&kind=history">Detection history (CSV)</L><L href="/api/reports/export?format=pdf&kind=history">Detection history (PDF)</L>
      <L href="/api/reports/export?format=csv&kind=comparison">Model comparison (CSV)</L><L href="/api/reports/export?format=pdf&kind=comparison">Model comparison (PDF)</L></div>
    <p className="text-xs text-slate-400">The comparison report contains the notebook's independent-test results; history reports contain this application's stored predictions.</p></div>);
}
