import { displayLabel, labelTheme } from "@/lib/labels";
import type { ClassProbability } from "@/lib/types";

export default function ProbabilityBars({
  probabilities,
}: {
  probabilities: ClassProbability[];
}) {
  return (
    <div className="flex flex-col gap-3">
      {probabilities.map((item) => {
        const theme = labelTheme(item.label);
        const percent = Math.min(100, Math.max(0, item.probability * 100));
        return (
          <div key={item.label}>
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-2 text-slate-300">
                <span className={`h-1.5 w-1.5 rounded-full ${theme.bar}`} />
                {displayLabel(item.label)}
              </span>
              <span className="font-mono text-slate-400">{percent.toFixed(1)}%</span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
              <div
                className={`h-full rounded-full ${theme.bar} transition-[width] duration-700 ease-out`}
                style={{ width: `${percent}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
