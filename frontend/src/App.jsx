import { useState } from "react";
import Dashboard from "./pages/Dashboard"; import Detection from "./pages/Detection"; import Analytics from "./pages/Analytics";
import Threats from "./pages/Threats"; import Reports from "./pages/Reports"; import About from "./pages/About";
const TABS = [["Dashboard", Dashboard], ["Detection", Detection], ["Analytics", Analytics], ["Threat monitoring", Threats], ["Reports", Reports], ["About", About]];
export default function App() {
  const [tab, setTab] = useState(0); const Page = TABS[tab][1];
  return (<div className="min-h-screen">
    <header className="border-b border-slate-700/60 bg-slate-950/80 px-4 py-3 flex flex-wrap items-center gap-4">
      <div className="text-lg font-semibold text-cyan-400">🛡 SDN DDoS Detection &amp; Monitoring System</div>
      <nav className="flex flex-wrap gap-1">{TABS.map(([n], i) => <button key={n} onClick={() => setTab(i)} className={`rounded-lg px-3 py-1.5 text-sm ${i === tab ? "bg-cyan-600 text-white" : "text-slate-300 hover:bg-slate-800"}`}>{n}</button>)}</nav>
      <span className="ml-auto rounded bg-amber-900/50 px-2 py-1 text-xs text-amber-200">Offline CSV detection · live SDN disabled</span>
    </header>
    <main className="mx-auto max-w-7xl p-4"><Page /></main></div>);
}
