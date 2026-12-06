import { apiUrl } from "@/lib/api";
import { displayLabel, labelTheme } from "@/lib/labels";
import type { DetectorPrediction, PredictionResponse } from "@/lib/types";
import MetadataPanel from "@/components/MetadataPanel";
import ProbabilityBars from "@/components/ProbabilityBars";

const DETECTOR_TITLES: Record<string, string> = {
  ai_generated: "AI-generated check",
  manipulated: "Manipulation check",
};

export default function ResultView({
  result,
  onReset,
}: {
  result: PredictionResponse;
  onReset: () => void;
}) {
  const models = Object.fromEntries(
    Object.entries(result.detectors).map(([name, detector]) => [name, detector.model]),
  );

  return (
    <div className="flex flex-col gap-4">
      <section className="rounded-2xl border border-white/10 bg-white/[0.03] p-6">
        <div className="flex flex-wrap items-start justify-between gap-5">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.24em] text-slate-400">
              Independent detector estimates
            </p>
            <p className="mt-2 truncate text-sm text-slate-200" title={result.filename}>
              {result.filename}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              processed in {Math.round(result.elapsed_ms)} ms
            </p>
          </div>
          <div className="flex gap-2">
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
        </div>
        <p className="mt-4 max-w-3xl text-[11px] leading-relaxed text-slate-400">
          {result.disclaimer}
        </p>
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        {Object.entries(result.detectors).map(([name, detector]) => (
          <DetectorCard key={name} name={name} detector={detector} previewUrl={result.preview_url} />
        ))}
      </section>

      <MetadataPanel metadata={result.metadata} models={models} />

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

function DetectorCard({
  name,
  detector,
  previewUrl,
}: {
  name: string;
  detector: DetectorPrediction;
  previewUrl: string;
}) {
  const theme = labelTheme(detector.label ?? "");
  const title = DETECTOR_TITLES[name] ?? name;

  return (
    <article className={`rounded-2xl border p-5 ${theme.card}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">{title}</h2>
          {detector.status === "loaded" && detector.label && detector.confidence !== null ? (
            <>
              <p className={`mt-2 text-2xl font-semibold ${theme.accentText}`}>
                {displayLabel(detector.label)}
              </p>
              <p className="mt-1 text-xs text-slate-400">
                {(detector.confidence * 100).toFixed(1)}% model confidence · uncalibrated
              </p>
            </>
          ) : (
            <p className="mt-2 text-sm text-amber-200">Detector unavailable</p>
          )}
        </div>
        <span className="rounded-full border border-white/10 px-2 py-1 text-[10px] text-slate-400">
          {detector.status}
        </span>
      </div>

      {detector.status === "loaded" ? (
        <div className="mt-4">
          {detector.confidence !== null ? (
            <div className="mb-4">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400">Top-class confidence</span>
                <span className="font-mono text-slate-300">
                  {(detector.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div
                role="progressbar"
                aria-label={`${title} top-class confidence`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={detector.confidence * 100}
                className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-white/[0.08]"
              >
                <div
                  className={`h-full rounded-full ${theme.bar}`}
                  style={{ width: `${detector.confidence * 100}%` }}
                />
              </div>
              {detector.label === "uncertain" ? (
                <p className="mt-1.5 text-[10px] text-amber-200/80">
                  Below the {(detector.threshold * 100).toFixed(0)}% decision threshold;
                  raw class probabilities are shown separately.
                </p>
              ) : null}
            </div>
          ) : null}
          <p className="mb-2 text-[10px] uppercase tracking-wider text-slate-500">
            Class probabilities
          </p>
          <ProbabilityBars probabilities={detector.probabilities} />
        </div>
      ) : (
        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          {detector.unavailable_reason ?? "Configure a trained checkpoint to enable this detector."}
        </p>
      )}

      <div className="mt-4 grid grid-cols-2 gap-3">
        <figure>
          <img
            src={apiUrl(previewUrl)}
            alt="Uploaded image preview"
            className="h-40 w-full rounded-lg border border-white/10 bg-black/40 object-contain"
          />
          <figcaption className="mt-2 text-[10px] uppercase tracking-wider text-slate-500">
            Original
          </figcaption>
        </figure>
        <figure>
          {detector.heatmap_url ? (
            <img
              src={apiUrl(detector.heatmap_url)}
              alt={`${title} Grad-CAM overlay`}
              className="h-40 w-full rounded-lg border border-white/10 bg-black/40 object-contain"
            />
          ) : (
            <div className="flex h-40 items-center justify-center rounded-lg border border-white/10 bg-black/20 text-xs text-slate-500">
              No heatmap
            </div>
          )}
          <figcaption className="mt-2 text-[10px] uppercase tracking-wider text-slate-500">
            Detector Grad-CAM
          </figcaption>
        </figure>
      </div>
      <p className="mt-3 text-[10px] leading-relaxed text-slate-500">
        Grad-CAM indicates coarse regions that influenced this detector; it is not a
        tampering mask.
      </p>
    </article>
  );
}
