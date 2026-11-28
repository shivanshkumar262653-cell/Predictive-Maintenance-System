import clsx from 'clsx';

const LEVELS: Record<string, { bg: string; text: string; label: string }> = {
  HEALTHY:  { bg: 'bg-green-500/15',  text: 'text-green-400',  label: 'Healthy' },
  LOW:      { bg: 'bg-lime-500/15',   text: 'text-lime-400',   label: 'Low' },
  MODERATE: { bg: 'bg-amber-500/15',  text: 'text-amber-400',  label: 'Moderate' },
  HIGH:     { bg: 'bg-orange-500/15', text: 'text-orange-400', label: 'High Risk' },
  CRITICAL: { bg: 'bg-red-500/15',    text: 'text-red-400',    label: 'Critical' },
};

interface Props {
  level: string;
  size?: 'sm' | 'md' | 'lg';
}

export default function RiskBadge({ level, size = 'sm' }: Props) {
  const config = LEVELS[level?.toUpperCase()] ?? { bg: 'bg-slate-700', text: 'text-slate-400', label: level };
  return (
    <span
      className={clsx(
        'inline-flex items-center font-semibold rounded-full tracking-wide',
        config.bg, config.text,
        size === 'sm'  && 'text-[10px] px-2 py-0.5',
        size === 'md'  && 'text-xs px-2.5 py-1',
        size === 'lg'  && 'text-sm px-3.5 py-1.5',
      )}
    >
      {config.label}
    </span>
  );
}
