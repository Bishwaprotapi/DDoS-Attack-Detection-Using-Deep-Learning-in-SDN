export const API = import.meta.env.VITE_API || "http://localhost:8000";
export async function get(path) { const r = await fetch(API + path); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail?.error || (await r.text())); return r.json(); }
export async function post(path, body, isForm) {
  const r = await fetch(API + path, { method: "POST", body: isForm ? body : JSON.stringify(body), headers: isForm ? {} : { "Content-Type": "application/json" } });
  const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)); return j;
}
