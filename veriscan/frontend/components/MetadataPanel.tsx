import type { MetadataSummary, ModelSummary } from "@/lib/types";

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB"];
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / 1024 ** exponent;
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
}

function basename(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

export default function MetadataPanel({
  metadata,
  models,
}: {
  metadata: MetadataSummary;
  models: Record<string, ModelSummary>;
}) {
  const exifEntries = Object.entries(metadata.exif);

  return (
    <section className="metadata-section">
      <h2 className="section-title">Metadata analysis</h2>
      <div className="metadata-table-wrap">
        <table className="metadata-table">
          <tbody>
            <MetadataRow label="Format" value={metadata.format} mono />
            <MetadataRow
              label="Dimensions"
              value={`${metadata.width} × ${metadata.height}`}
              mono
            />
            <MetadataRow label="Size" value={formatBytes(metadata.size_bytes)} mono />
            <MetadataRow label="Color mode" value={metadata.mode} mono />
            <MetadataRow label="EXIF" value={metadata.has_exif ? "Present" : "Absent"} mono />
            <MetadataRow label="GPS" value={metadata.gps_present ? "Present" : "Absent"} mono />
            <MetadataRow label="SHA-256" value={metadata.sha256} mono />
          </tbody>
        </table>
      </div>

      <details className="metadata-extras">
        <summary>Additional metadata and model details</summary>
        {exifEntries.length > 0 ? (
          <div>
            <p className="metadata-note">EXIF fields</p>
            <dl>
              {exifEntries.map(([key, value]) => (
                <div key={key}>
                  <dt>{key}:</dt>
                  <dd title={value}>{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        ) : null}

        {metadata.hints.length > 0 ? (
          <div className="metadata-hints">
            <p className="metadata-note">Generator / editor keywords</p>
            <ul>
              {metadata.hints.map((hint) => (
                <li key={`${hint.field}-${hint.keyword}`}>
                  <span className="mono">{hint.field}</span> · {hint.keyword} — {hint.value}
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        {metadata.observations.length > 0 ? (
          <ul className="metadata-observations">
            {metadata.observations.map((observation) => (
              <li key={observation}>{observation}</li>
            ))}
          </ul>
        ) : null}

        <p className="metadata-note">
          Metadata can be edited, forged or stripped by anyone. Use it as a lead for further
          investigation, never as a conclusion.
        </p>

        <h3 className="metadata-note">Detector model context</h3>
        <ul className="model-list">
          {Object.entries(models).map(([name, model]) => (
            <li key={name}>
              <p className="model-name">{name.replace(/_/g, " ")} · {model.status}</p>
              <p className="model-detail">Backbone: {model.name}</p>
              <p className="model-detail">Input: {model.image_size} px</p>
              <p className="model-detail">Device: {model.device}</p>
              <p className="model-detail mono">Checkpoint: {basename(model.checkpoint)}</p>
              {model.unavailable_reason ? (
                <p className="model-detail">{model.unavailable_reason}</p>
              ) : null}
              {model.validation_metrics?.macro_f1 !== undefined ? (
                <p className="model-detail">
                  Training validation macro-F1:{" "}
                  <span className="mono">
                    {(model.validation_metrics.macro_f1 * 100).toFixed(1)}%
                  </span>
                  ; not a guarantee on this upload or unseen sources.
                </p>
              ) : null}
            </li>
          ))}
        </ul>
        <p className="metadata-note">
          All detection runs on models trained for this project. No third-party or paid
          inference APIs are used.
        </p>
      </details>
    </section>
  );
}

function MetadataRow({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td className={mono ? "mono" : undefined}>{value}</td>
    </tr>
  );
}
