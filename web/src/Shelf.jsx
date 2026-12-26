import { Truck, nice, short } from "./App.jsx";

const sum = (a) => a.reduce((x, y) => x + y, 0);

/* one square per product and day: neutral when all went well, violet when it ran out, amber when stock spoiled */
function colour(d, i) {
  const lost = (d.demand[i] - d.sold[i]) / Math.max(d.demand[i], 0.01);
  const bad = d.spoiled[i] / Math.max(d.sold[i] + d.spoiled[i], 0.01);
  const lead = lost >= bad ? ["--out", lost] : ["--spoil", bad];
  const amount = lead[1] < 0.02 ? 0 : 18 + 82 * Math.min(1, lead[1]);
  return `color-mix(in oklab, var(${lead[0]}) ${amount.toFixed(0)}%, var(--fine))`;
}

export default function Shelf({ title, run, products, day, setDay }) {
  const days = run.days;
  const d = day === null ? null : days[day];
  const move = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    setDay(Math.min(days.length - 1, Math.max(0, (day ?? -step) + step)));
  };
  return (
    <section>
      <div className="shelfhead">
        <h2>{title}</h2>
        <p aria-live="polite">
          {d
            ? `${nice(d.date)}: sold ${sum(d.sold).toFixed(1)} of ${sum(d.demand).toFixed(1)}, spoiled ${sum(d.spoiled).toFixed(1)}, ${sum(d.stock).toFixed(1)} left on the shelf`
            : `${run.summary.trucks} trucks, ${(100 * run.summary.served).toFixed(0)}% of demand served, ${run.summary.spoiled.toFixed(1)} units spoiled`}
        </p>
      </div>
      <div className="scroll">
        <div className="grid" style={{ "--n": days.length }} tabIndex={0} role="group" onKeyDown={move}
          onMouseLeave={() => setDay(null)} onBlur={() => setDay(null)}
          aria-label={`${title}, day by day. Use the left and right arrow keys to read each day.`}>
          <span className="name" />
          {days.map((x, t) => (
            // a truck ordered in the evening arrives two mornings later, one row after the day it is logged on
            <span key={x.date} className={"truck" + (day === t ? " on" : "")} onMouseEnter={() => setDay(t)}>{t > 0 && days[t - 1].truck && <Truck />}</span>
          ))}
          {products.map((p, i) => [
            <span key={p} className="name">Product {p}</span>,
            ...days.map((x, t) => <span key={p + x.date} className={"cell" + (day === t ? " on" : "")} style={{ background: colour(x, i) }} onMouseEnter={() => setDay(t)} />),
          ])}
          <span className="name" />
          {days.map((x, t) => <span key={x.date} className="date">{t % 7 === 0 ? short(x.date) : ""}</span>)}
        </div>
      </div>
    </section>
  );
}
