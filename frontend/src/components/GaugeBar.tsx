interface Props {
  value: number;      // 0 – 100
  label?: string;
  showValue?: boolean;
}

export default function GaugeBar({ value, label, showValue = true }: Props) {
  const pct  = Math.min(100, Math.max(0, value));
  const hue  = pct < 30 ? 142 : pct < 55 ? 80 : pct < 70 ? 45 : pct < 82 ? 25 : 0;  // green -> yellow -> red
  const color = `hsl(${hue}, 72%, 55%)`;

  return (
    <div className="space-y-1.5">
      {(label || showValue) && (
        <div className="flex justify-between items-center text-xs">
          {label && <span className="text-slate-400">{label}</span>}
          {showValue && <span className="font-semibold text-slate-200">{pct.toFixed(1)}/100</span>}
        </div>
      )}
      <div className="w-full h-3 bg-slate-700 rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <div className="flex justify-between text-[9px] text-slate-600">
        <span>0</span>
        <span>25</span>
        <span>50</span>
        <span>75</span>
        <span>100</span>
      </div>
    </div>
  );
}
