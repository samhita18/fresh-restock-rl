import { useEffect, useState } from "react";
import Shelf from "./Shelf.jsx";
import LeadChart from "./LeadChart.jsx";

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Request failed (${r.status})`);
  return r.json();
}

export const nice = (iso) =>
  new Date(iso + "T00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });

export const short = (iso) =>
  new Date(iso + "T00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });

export default function App() {
  const [meta, setMeta] = useState(null);
  const [store, setStore] = useState(0);
  const [rule, setRule] = useState(null);
  const [runs, setRuns] = useState(null); // { rl, rule }
  const [day, setDay] = useState(null); // hovered or focused day, shared by every chart
  const [error, setError] = useState(null);

  useEffect(() => {
    get("/api/meta").then((m) => { setMeta(m); setRule(m.best_rule); }).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!rule) return;
    let stale = false; // ignore answers that arrive after the selection changed
    Promise.all([get(`/api/replay?store=${store}&policy=rl`), get(`/api/replay?store=${store}&policy=${rule}`)])
      .then(([rl, other]) => { if (!stale) { setRuns({ rl, rule: other }); setError(null); } })
      .catch((e) => { if (!stale) setError(e.message); });
    return () => { stale = true; };
  }, [store, rule]);

  if (error) return <main><p role="alert">Could not load the replay: {error}. Check that the API is running, then reload.</p></main>;
  if (!meta || !runs) return <main><p>Loading the replay…</p></main>;

  const ruleName = meta.policies.find((p) => p.id === rule).name;
  const diff = runs.rl.summary.profit - runs.rule.summary.profit;
  const pct = (100 * Math.abs(diff)) / Math.abs(runs.rule.summary.profit);

  return (
    <main>
      <header>
        <h1>
          {Math.abs(pct) < 0.05 ? "The agent and the rule earned the same" : `The agent earned ${pct.toFixed(1)}% ${diff > 0 ? "more" : "less"} than the rule`}
          {" "}at store {meta.stores[store].store}
        </h1>
        <p>
          Each evening, both decide whether to pay for a truck and what to load. They face the same {meta.days} days of real
          customer demand, at a store the agent never trained on. Costs are assumed.
        </p>
        <div className="controls">
          <label>Store
            <select value={store} onChange={(e) => setStore(+e.target.value)}>
              {meta.stores.map((s) => <option key={s.id} value={s.id}>{s.store}</option>)}
            </select>
          </label>
          <label>Rule to compare
            <select value={rule} onChange={(e) => setRule(e.target.value)}>
              {meta.policies.filter((p) => p.id !== "rl").map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
        </div>
      </header>

      <div className="key" aria-hidden="true">
        <span>Spoiled</span><i className="ramp" /><span>Ran out</span>
        <span className="keytruck"><Truck /> truck arrives</span>
      </div>

      <Shelf title="RL agent" run={runs.rl} products={meta.stores[store].products} day={day} setDay={setDay} />
      <Shelf title={ruleName} run={runs.rule} products={meta.stores[store].products} day={day} setDay={setDay} />
      <LeadChart runs={runs} ruleName={ruleName} day={day} setDay={setDay} />
      <Totals runs={runs} ruleName={ruleName} />

      <footer>
        Demand: <a href="https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K">FreshRetailNet-50K</a> by
        Dingdong-Inc, CC BY 4.0, processed to recover demand hidden by empty shelves. Sales are in the dataset's scaled units.
      </footer>
    </main>
  );
}

export function Truck() {
  return <svg viewBox="0 0 16 10" width="16" height="10"><path d="M0 0h10v7H0zM10.7 2.4h3L16 5v2h-5.3z" /><circle cx="3.5" cy="8" r="1.8" /><circle cx="12.5" cy="8" r="1.8" /></svg>;
}

function Totals({ runs, ruleName }) {
  const rows = [
    ["Profit", (s) => s.profit.toFixed(1)],
    ["Demand served", (s) => (100 * s.served).toFixed(1) + "%"],
    ["Units not served", (s) => s.lost.toFixed(1)],
    ["Units spoiled", (s) => s.spoiled.toFixed(1)],
    ["Trucks", (s) => s.trucks],
  ];
  return (
    <table>
      <caption>Totals for the period</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">RL agent</th><th scope="col">{ruleName}</th></tr></thead>
      <tbody>{rows.map(([n, f]) => <tr key={n}><th scope="row">{n}</th><td>{f(runs.rl.summary)}</td><td>{f(runs.rule.summary)}</td></tr>)}</tbody>
    </table>
  );
}
