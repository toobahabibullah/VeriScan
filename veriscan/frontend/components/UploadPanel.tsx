"use client";

import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

interface UploadPanelProps {
  file: File | null;
  previewUrl: string | null;
  busy: boolean;
  onSelect: (file: File) => void;
  onAnalyze: () => void;
  onClear: () => void;
}

export default function UploadPanel({
  file,
  previewUrl,
  busy,
  onSelect,
  onAnalyze,
  onClear,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleInput = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = event.target.files?.[0];
    if (selected) {
      onSelect(selected);
    }
    event.target.value = "";
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) {
      onSelect(dropped);
    }
  };

  return (
    <aside className="flex flex-col gap-4 rounded-2xl border border-white/10 bg-white/[0.03] p-4">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
        className={`flex min-h-[260px] flex-1 cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border border-dashed p-4 text-center transition ${
          dragging
            ? "border-cyan-400/70 bg-cyan-400/[0.06]"
            : "border-white/15 bg-black/20 hover:border-white/25 hover:bg-black/30"
        }`}
      >
        {previewUrl && file ? (
          <>
            <img
              src={previewUrl}
              alt="Selected image preview"
              className="max-h-60 w-full rounded-lg object-contain"
            />
            <div className="w-full min-w-0">
              <p className="truncate text-xs font-medium text-slate-200">{file.name}</p>
              <p className="text-[11px] text-slate-500">
                {(file.size / (1024 * 1024)).toFixed(2)} MB · click to replace
              </p>
            </div>
          </>
        ) : (
          <>
            <div className="grid h-12 w-12 place-items-center rounded-xl border border-white/10 bg-white/[0.04]">
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                className="h-6 w-6 text-cyan-300"
              >
                <path d="M12 16V4m0 0 4 4m-4-4L8 8" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <p className="text-sm font-medium text-slate-200">Drop an image here</p>
              <p className="mt-1 text-[11px] text-slate-500">
                or click to browse
              </p>
            </div>
            <p className="text-[10px] uppercase tracking-wider text-slate-600">
              JPEG · PNG · WEBP · BMP · TIFF — up to 10 MB
            </p>
          </>
        )}

        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff,.tif,.tiff"
          className="sr-only"
          onChange={handleInput}
        />
      </div>

      <div className="flex gap-2">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="flex-1 rounded-lg border border-white/15 bg-white/[0.04] px-3 py-2 text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
        >
          Choose image
        </button>
        <button
          type="button"
          onClick={onAnalyze}
          disabled={!file || busy}
          className="flex-1 rounded-lg bg-cyan-400 px-3 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
        >
          {busy ? "Analyzing…" : "Analyze image"}
        </button>
      </div>

      {file ? (
        <button
          type="button"
          onClick={onClear}
          disabled={busy}
          className="text-xs text-slate-500 transition hover:text-slate-300 disabled:opacity-50"
        >
          Clear selection
        </button>
      ) : null}

      <p className="text-[10px] leading-relaxed text-slate-600">
        Uploads are sent to your FastAPI backend and stored under{" "}
        <code className="rounded bg-white/5 px-1 py-0.5 font-mono">reports/</code> so the
        PDF report can be generated. Run the backend locally and delete job folders you no
        longer need.
      </p>
    </aside>
  );
}
