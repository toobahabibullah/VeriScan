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
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
      <section className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-white">Metadata analysis</h3>
          <span className="rounded-full border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 text-[10px] text-amber-200/90">
            weak, editable signals
          </span>
        </div>

        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-xs sm:grid-cols-3">
          <Item label="Format" value={metadata.format} />
          <Item label="Dimensions" value={`${metadata.width} × ${metadata.height}`} />
          <Item label="Size" value={formatBytes(metadata.size_bytes)} />
          <Item label="Color mode" value={metadata.mode} />
          <Item label="EXIF" value={metadata.has_exif ? "Present" : "Absent"} />
          <Item label="GPS" value={metadata.gps_present ? "Present" : "Absent"} />
        </dl>

        <div className="mt-3">
          <p className="text-[10px] uppercase tracking-wider text-slate-500">SHA-256</p>
          <p className="mt-1 break-all font-mono text-[10px] leading-relaxed text-slate-400">
            {metadata.sha256}
          </p>
        </div>

        {exifEntries.length > 0 ? (
          <div className="mt-4">
            <p className="text-[10px] uppercase tracking-wider text-slate-500">EXIF fields</p>
            <dl className="mt-1 grid gap-x-4 gap-y-1 text-[11px] sm:grid-cols-2">
              {exifEntries.map(([key, value]) => (
                <div key={key} className="flex min-w-0 gap-1">
                  <dt className="shrink-0 text-slate-500">{key}:</dt>
                  <dd className="truncate text-slate-300" title={value}>
                    {value}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        ) : null}

        {metadata.hints.length > 0 ? (
          <div className="mt-4 rounded-lg border border-amber-400/20 bg-amber-400/[0.05] p-3">
            <p className="text-[10px] uppercase tracking-wider text-amber-200/80">
              Generator / editor keywords
            </p>
            <ul className="mt-1 space-y-1">
              {metadata.hints.map((hint) => (
                <li key={`${hint.field}-${hint.keyword}`} className="text-[11px] text-amber-100/80">
                  <span className="font-mono text-amber-300/90">{hint.field}</span> ·{" "}
                  <span className="font-medium">{hint.keyword}</span> —{" "}
                  <span className="text-amber-100/60">{hint.value}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        {metadata.observations.length > 0 ? (
          <ul className="mt-4 space-y-1.5">
            {metadata.observations.map((observation) => (
              <li key={observation} className="text-[11px] leading-relaxed text-slate-400">
                • {observation}
              </li>
            ))}
          </ul>
        ) : null}

        <p className="mt-4 text-[10px] leading-relaxed text-slate-600">
          Metadata can be edited, forged or stripped by anyone. Use it as a lead for further
          investigation, never as a conclusion.
        </p>
      </section>

      <section className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
        <h3 className="text-sm font-semibold text-white">Detector model context</h3>
        <div className="mt-4 space-y-5">
          {Object.entries(models).map(([name, model]) => (
            <div key={name} className="border-b border-white/10 pb-4 last:border-0 last:pb-0">
              <p className="text-[10px] uppercase tracking-wider text-slate-500">
                {name.replace(/_/g, " ")} · {model.status}
              </p>
              <dl className="mt-2 space-y-2 text-xs">
                <Item label="Backbone" value={model.name} />
                <Item label="Input" value={`${model.image_size} px`} />
                <Item label="Device" value={model.device} />
                <Item label="Checkpoint" value={basename(model.checkpoint)} mono />
              </dl>
              {model.unavailable_reason ? (
                <p className="mt-2 break-words text-[10px] text-amber-200/70">
                  {model.unavailable_reason}
                </p>
              ) : null}
              {model.validation_metrics?.macro_f1 !== undefined ? (
                <p className="mt-2 text-[10px] text-slate-500">
                  Training validation macro-F1:{" "}
                  {(model.validation_metrics.macro_f1 * 100).toFixed(1)}%; not a guarantee on
                  this upload or unseen sources.
                </p>
              ) : null}
            </div>
          ))}
        </div>

        <p className="mt-4 text-[10px] leading-relaxed text-slate-600">
          All detection runs on models trained for this project. No third-party or paid
          inference APIs are used.
        </p>
      </section>
    </div>
  );
}

function Item({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-[10px] uppercase tracking-wider text-slate-500">{label}</dt>
      <dd className={`truncate text-slate-200 ${mono ? "font-mono text-[11px]" : ""}`} title={value}>
        {value}
      </dd>
    </div>
  );
}
