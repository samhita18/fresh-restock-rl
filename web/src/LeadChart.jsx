import { useEffect, useRef, useState } from "react";
import { nice, short } from "./App.jsx";

const H = 220, TOP = 14, BOTTOM = 26, LEFT = 40, RIGHT = 14;
const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);

/* running profit of the agent minus the rule: above zero, the agent is ahead */
export default function LeadChart({ runs, ruleName, day, setDay }) {
  const box = useRef(null);
  const [W, setW] = useState(900);
  useEffect(() => {
    const o = new ResizeObserver(([e]) => setW(Math.max(300, e.contentRect.width)));
    o.observe(box.current);
    return () => o.disconnect();
  }, []);

  const days = runs.rl.days, n = days.length;
  let sum = 0;
  const lead = days.map((d, t) => (sum += d.profit - runs.rule.days[t].profit));
  const lo = Math.min(-1, ...lead), hi = Math.max(1, ...lead);
  const x = (t) => LEFT + (t / (n - 1)) * (W - LEFT - RIGHT);
  const y = (v) => H - BOTTOM - ((v - lo) / (hi - lo)) * (H - TOP - BOTTOM);
  const step = [1, 2, 5, 10, 20, 50].find((s) => (hi - lo) / s <= 5) || 100;
  const ticks = []; for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  const hover = (e) => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    setDay(Math.min(n - 1, Math.max(0, Math.round(((px - LEFT) / (W - LEFT - RIGHT)) * (n - 1)))));
  };
  const at = day ?? n - 1;
  return (
    <section>
      <div className="shelfhead">
        <h2>The agent's lead in total profit</h2>
        <p>{nice(days[at].date)}: {signed(lead[at])} compared with {ruleName.toLowerCase()}</p>
      </div>
      <div ref={box}>
        <svg width={W} height={H} role="img" onMouseMove={hover} onMouseLeave={() => setDay(null)}
          aria-label={`Running profit of the agent minus ${ruleName}. It ends at ${signed(lead[n - 1])}.`}>
          {ticks.map((v) => <g key={v}><line className={v === 0 ? "zero" : "gridline"} x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text className="tick" x={LEFT - 8} y={y(v) + 4} textAnchor="end">{v < 0 ? "−" + -v : v}</text></g>)}
          {days.map((d, t) => t % 7 === 0 && t < n - 2 && <text key={d.date} className="tick" x={x(t)} y={H - 6} textAnchor={t ? "middle" : "start"}>{short(d.date)}</text>)}
          {day !== null && <line className="cross" x1={x(day)} x2={x(day)} y1={TOP} y2={H - BOTTOM} />}
          <path className="line" d={"M" + lead.map((v, t) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join("L")} />
          <circle className="dot" cx={x(at)} cy={y(lead[at])} r="4.5" />
        </svg>
      </div>
    </section>
  );
}
