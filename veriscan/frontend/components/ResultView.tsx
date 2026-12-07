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
    <div className="workspace">
      <div className="result-actions">
        <div className="result-file">
          <p className="result-file-name" title={result.filename}>
            {result.filename}
          </p>
          <p className="result-time">Processed in {Math.round(result.elapsed_ms)} ms</p>
        </div>
        <div className="result-action-links">
          <a
            href={apiUrl(result.report_url)}
            target="_blank"
            rel="noreferrer"
            className="button button-secondary"
          >
            Download PDF report
          </a>
          <button type="button" onClick={onReset} className="button-text">
            Analyze another image
          </button>
        </div>
      </div>

      <section className="result-grid" aria-label="Detector results">
        {Object.entries(result.detectors).map(([name, detector]) => (
          <DetectorCard
            key={name}
            name={name}
            detector={detector}
            previewUrl={result.preview_url}
          />
        ))}
      </section>

      <MetadataPanel metadata={result.metadata} models={models} />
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
  const confidence = detector.confidence === null
    ? null
    : Math.min(1, Math.max(0, detector.confidence));
  const confidencePercent = confidence === null ? null : confidence * 100;

  return (
    <article className="detector-card">
      <h2 className="detector-title">{title}</h2>
      {detector.status === "loaded" && detector.label && confidencePercent !== null ? (
        <>
          <p className={`detector-label ${theme.accentText}`}>
            {displayLabel(detector.label)}
          </p>
          <p className="detector-meta">
            <span className="mono">{confidencePercent.toFixed(1)}%</span> model confidence ·
            uncalibrated
          </p>
          <div className="confidence">
            <div className="confidence-heading">
              <span>Top-class confidence</span>
              <span className="confidence-value">{confidencePercent.toFixed(1)}%</span>
            </div>
            <div
              className="confidence-track"
              role="progressbar"
              aria-label={`${title} top-class confidence`}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={confidencePercent}
            >
              <div
                className={`confidence-fill ${theme.bar}`}
                style={{ width: `${confidencePercent}%` }}
              />
            </div>
            {detector.label === "uncertain" ? (
              <p className="threshold-note">
                Below the{" "}
                <span className="mono">{(detector.threshold * 100).toFixed(0)}%</span> decision
                threshold; raw class probabilities are shown separately.
              </p>
            ) : null}
          </div>
          <p className="probability-heading">Class probabilities</p>
          <ProbabilityBars probabilities={detector.probabilities} />
        </>
      ) : (
        <p className="detector-unavailable">
          {detector.unavailable_reason ?? "Detector unavailable. Configure a trained checkpoint to enable this detector."}
        </p>
      )}

      <div className="detector-images">
        <figure>
          <img src={apiUrl(previewUrl)} alt="Original uploaded image" />
          <figcaption className="image-caption">Original</figcaption>
        </figure>
        <figure>
          {detector.heatmap_url ? (
            <img src={apiUrl(detector.heatmap_url)} alt={`${title} Grad-CAM heatmap`} />
          ) : (
            <div className="no-heatmap">No heatmap</div>
          )}
          <figcaption className="image-caption">Detector Grad-CAM</figcaption>
        </figure>
      </div>
      <p className="image-note">
        Grad-CAM indicates coarse regions that influenced this detector; it is not a tampering
        mask.
      </p>
    </article>
  );
}
