import { displayLabel, labelTheme } from "@/lib/labels";
import type { ClassProbability } from "@/lib/types";

export default function ProbabilityBars({
  probabilities,
}: {
  probabilities: ClassProbability[];
}) {
  return (
    <div className="probability-list">
      {probabilities.map((item) => {
        const theme = labelTheme(item.label);
        const percent = Math.min(100, Math.max(0, item.probability * 100));
        return (
          <div key={item.label}>
            <div className="probability-row-head">
              <span>{displayLabel(item.label)}</span>
              <span className="probability-value">{percent.toFixed(1)}%</span>
            </div>
            <div className="probability-track" aria-hidden="true">
              <div
                className={`probability-fill ${theme.bar}`}
                style={{ width: `${percent}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
