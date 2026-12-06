"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import UploadPanel from "@/components/UploadPanel";
import ResultView from "@/components/ResultView";
import { predict } from "@/lib/api";
import type { PredictionResponse } from "@/lib/types";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ACCEPTED_IMAGE_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/bmp",
  "image/tiff",
]);

export default function ScanWorkspace() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const objectUrlRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
    };
  }, []);

  const selectFile = useCallback((next: File) => {
    const isTiffExtension = /\.(tif|tiff)$/i.test(next.name);
    if (!ACCEPTED_IMAGE_TYPES.has(next.type) && !isTiffExtension) {
      setError("Please choose a JPEG, PNG, WEBP, BMP or TIFF image.");
      return;
    }
    if (next.size > MAX_UPLOAD_BYTES) {
      setError("Image is larger than 10 MB. Resize it first, or raise inference.max_upload_mb.");
      return;
    }

    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
    const url = URL.createObjectURL(next);
    objectUrlRef.current = url;

    setPreviewUrl(url);
    setFile(next);
    setResult(null);
    setError(null);
  }, []);

  const analyze = useCallback(async () => {
    if (!file || busy) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const response = await predict(file);
      setResult(response);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }, [file, busy]);

  const reset = useCallback(() => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setPreviewUrl(null);
    setFile(null);
    setResult(null);
    setError(null);
  }, []);

  return (
    <div className="flex flex-col gap-5">
      {error ? (
        <div
          role="alert"
          className="rounded-xl border border-red-400/30 bg-red-400/10 px-4 py-3 text-sm text-red-200"
        >
          {error}
        </div>
      ) : null}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,360px)_minmax(0,1fr)]">
        <UploadPanel
          file={file}
          previewUrl={previewUrl}
          busy={busy}
          onSelect={selectFile}
          onAnalyze={analyze}
          onClear={reset}
        />

        <div className="min-h-[440px]">
          {busy ? (
            <LoadingState />
          ) : result ? (
            <ResultView result={result} onReset={reset} />
          ) : (
            <EmptyState />
          )}
        </div>
      </div>
    </div>
  );
}

function LoadingState() {
  return (
    <div className="flex h-full min-h-[440px] flex-col items-center justify-center gap-4 rounded-2xl border border-white/10 bg-white/[0.02] p-8 text-center">
      <span className="h-10 w-10 animate-spin rounded-full border-2 border-slate-600 border-t-cyan-400" />
      <div>
        <p className="text-sm font-medium text-slate-200">Running forensic screening…</p>
        <p className="mt-1 text-xs text-slate-500">
          CNN inference, Grad-CAM and metadata extraction
        </p>
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="flex h-full min-h-[440px] flex-col justify-center gap-6 rounded-2xl border border-dashed border-white/10 bg-white/[0.02] p-8">
      <div>
        <p className="text-[11px] font-medium uppercase tracking-[0.22em] text-cyan-300/80">
          How it works
        </p>
        <h2 className="mt-2 text-xl font-semibold text-white">
          Two independent detectors
        </h2>
        <p className="mt-2 max-w-xl text-sm leading-relaxed text-slate-400">
          Upload an image to run a CIFAKE-trained AI-generated detector and a CASIA 2.0-trained
          manipulation detector. Each returns its own probabilities and Grad-CAM heatmap,
          alongside metadata and a downloadable report.
        </p>
      </div>

      <ol className="grid gap-3 sm:grid-cols-3">
        {[
          {
            step: "01",
            title: "CNN classifier",
            body: "CIFAKE-trained model distinguishes real from AI-generated images.",
          },
          {
            step: "02",
            title: "Grad-CAM",
            body: "Each detector has its own heatmap showing influential image regions.",
          },
          {
            step: "03",
            title: "Metadata",
            body: "EXIF/XMP/text fields are summarised as weak, editable indicators only.",
          },
        ].map((item) => (
          <li
            key={item.step}
            className="rounded-xl border border-white/10 bg-white/[0.03] p-4"
          >
            <span className="font-mono text-[11px] text-cyan-300/70">{item.step}</span>
            <p className="mt-1 text-sm font-medium text-slate-200">{item.title}</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500">{item.body}</p>
          </li>
        ))}
      </ol>

      <div className="flex flex-wrap gap-2 text-[11px]">
        {[
          ["AI-generated detector", "real / AI-generated"],
          ["Manipulation detector", "authentic / manipulated"],
        ].map(([detector, classes]) => (
          <span
            key={detector}
            className="rounded-full border border-white/10 bg-white/[0.03] px-3 py-1 text-slate-400"
          >
            {detector}: {classes}
          </span>
        ))}
      </div>
    </div>
  );
}
