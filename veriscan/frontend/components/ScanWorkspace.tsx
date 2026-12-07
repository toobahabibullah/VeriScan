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

const FALLBACK_LIMITATIONS = [
  "These are screening estimates from independent classifiers, not proof of authenticity, origin, or tampering.",
  "The AI-generated detector was trained on CIFAKE and the manipulation detector on CASIA 2.0; neither dataset represents every image source or manipulation type.",
  "Softmax confidence is uncalibrated; treat it as a relative score, and read the full probability distribution.",
  "Metadata (EXIF/XMP/text chunks) is trivially editable and often stripped by social platforms, so it can support but never establish a conclusion.",
  "Each Grad-CAM highlights coarse regions that influenced its detector; neither is a pixel-accurate tampering mask.",
  "Accuracy drops on generators, cameras, compression pipelines and editors that were not represented in the training data.",
  "This version does not verify C2PA/Content Credentials or cryptographic provenance.",
  "Do not use the output as the sole basis for accusations, moderation decisions, or legal conclusions. Pair it with provenance, source analysis and human review.",
];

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
    <div className="workspace">
      <details className="notice">
        <summary>
          <span>Research prototype · screening estimates only</span>
        </summary>
        <div className="notice-content">
          <p>
            <strong>Research prototype.</strong> VeriScan independently estimates whether an
            image looks real or AI-generated, and whether it looks authentic or manipulated. It
            cannot prove authenticity and must not be used as sole evidence.
          </p>
          {result ? <p>{result.disclaimer}</p> : null}
          <ul>
            {(result?.limitations ?? FALLBACK_LIMITATIONS).map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </details>

      {busy ? (
        <LoadingState />
      ) : result ? (
        <ResultView result={result} onReset={reset} />
      ) : (
        <>
          <UploadPanel
            file={file}
            previewUrl={previewUrl}
            onSelect={selectFile}
            onAnalyze={analyze}
            onClear={reset}
          />
          {error ? (
            <div className="error-box" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="button button-secondary"
                onClick={analyze}
                disabled={!file}
              >
                Retry
              </button>
            </div>
          ) : null}
          <p className="how-line">
            How it works: two independent models estimate AI generation and manipulation cues.
          </p>
        </>
      )}
    </div>
  );
}

function LoadingState() {
  return (
    <div className="loading-state" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span>Analyzing image...</span>
    </div>
  );
}
