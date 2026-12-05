import { apiUrl } from "@/lib/api";
import { displayLabel, labelTheme } from "@/lib/labels";
import type { PredictionResponse } from "@/lib/types";
import MetadataPanel from "@/components/MetadataPanel";
import ProbabilityBars from "@/components/ProbabilityBars";

export default function ResultView({
  result,
  onReset,
}: {
  result: PredictionResponse;
  onReset: () => void;
}) {
  const theme = labelTheme(result.label);

  return (
    <div className="flex flex-col gap-4">
      <section
        className={`relative overflow-hidden rounded-2xl border p-6 ${theme.card} ${theme.glow}`}
      >
        <div className="flex flex-wrap items-start justify-between gap-5">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.24em] text-slate-400">
              Screening estimate
            </p>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <h2 className={`text-3xl font-semibold tracking-tight ${theme.accentText}`}>
                {displayLabel(result.label)}
              </h2>
              <span className="rounded-full border border-white/10 bg-black/20 px-2 py-0.5 text-[10px] text-slate-400">
                not proof of authenticity
              </span>
            </div>
            <p className="mt-2 truncate text-xs text-slate-400" title={result.filename}>
              {result.filename} · processed in {Math.round(result.elapsed_ms)} ms
            </p>
          </div>

          <div className="text-right">
            <p className="text-[10px] uppercase tracking-[0.2em] text-slate-400">
              Model confidence
            </p>
            <p className="mt-1 text-4xl font-semibold tabular-nums text-white">
              {(result.confidence * 100).toFixed(1)}
              <span className="ml-0.5 text-lg font-normal text-slate-400">%</span>
            </p>
            <p className="mt-1 text-[10px] text-slate-500">uncalibrated softmax</p>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap gap-2">
          <a
            href={apiUrl(result.report_url)}
            target="_blank"
            rel="noreferrer"
            className="rounded-lg bg-white/95 px-4 py-2 text-sm font-semibold text-slate-900 transition hover:bg-white"
          >
            Download PDF report
          </a>
          <button
            type="button"
            onClick={onReset}
            className="rounded-lg border border-white/15 bg-white/[0.04] px-4 py-2 text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
          >
            Scan another image
          </button>
        </div>

        <p className="mt-4 max-w-3xl text-[11px] leading-relaxed text-slate-400">
          {result.disclaimer}
        </p>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
          <h3 className="text-sm font-semibold text-white">Class probabilities</h3>
          <p className="mt-1 text-[11px] text-slate-500">
            Compare the whole distribution, not only the top score.
          </p>
          <div className="mt-4">
            <ProbabilityBars probabilities={result.probabilities} />
          </div>
        </section>

        <section className="grid grid-cols-2 gap-3 rounded-2xl border border-white/10 bg-white/[0.03] p-4">
          <figure className="min-w-0">
            <img
              src={apiUrl(result.preview_url)}
              alt="Uploaded image preview"
              className="h-52 w-full rounded-lg border border-white/10 bg-black/40 object-contain"
            />
            <figcaption className="mt-2 text-[10px] uppercase tracking-wider text-slate-500">
              Original upload
            </figcaption>
          </figure>
          <figure className="min-w-0">
            <img
              src={apiUrl(result.heatmap_url)}
              alt="Grad-CAM overlay highlighting influential regions"
              className="h-52 w-full rounded-lg border border-white/10 bg-black/40 object-contain"
            />
            <figcaption className="mt-2 text-[10px] uppercase tracking-wider text-slate-500">
              Grad-CAM overlay
            </figcaption>
          </figure>
          <p className="col-span-2 text-[10px] leading-relaxed text-slate-600">
            Grad-CAM is a coarse explanation of where the model looked. High activation does
            not mean a pixel was manipulated.
          </p>
        </section>
      </div>

      <MetadataPanel metadata={result.metadata} model={result.model} />

      <details className="group rounded-2xl border border-amber-400/20 bg-amber-400/[0.04] p-4">
        <summary className="cursor-pointer list-none text-sm font-medium text-amber-200/90">
          <span className="mr-2 inline-block transition group-open:rotate-90">›</span>
          Limitations &amp; responsible use
        </summary>
        <ul className="mt-3 space-y-1.5 pl-4">
          {result.limitations.map((item) => (
            <li key={item} className="text-[11px] leading-relaxed text-amber-100/70">
              • {item}
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}
