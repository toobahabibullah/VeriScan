"use client";

import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

interface UploadPanelProps {
  file: File | null;
  previewUrl: string | null;
  onSelect: (file: File) => void;
  onAnalyze: () => void;
  onClear: () => void;
}

export default function UploadPanel({
  file,
  previewUrl,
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
    <section className="upload-card" aria-label="Upload an image">
      <div
        className={`upload-dropzone${dragging ? " is-dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        {file && previewUrl ? (
          <div className="file-preview">
            <img src={previewUrl} alt={`Preview of ${file.name}`} />
            <div className="file-info">
              <p className="file-name" title={file.name}>
                {file.name}
              </p>
              <p className="file-size">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
            </div>
          </div>
        ) : (
          <>
            <p className="upload-title">Drop an image here</p>
            <p className="upload-hint">or choose a file from your device</p>
            <p className="upload-formats">JPEG, PNG, WEBP, BMP or TIFF · up to 10 MB</p>
          </>
        )}

        <input
          ref={inputRef}
          id="image-upload"
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff,.tif,.tiff"
          className="sr-only"
          onChange={handleInput}
          aria-label="Choose an image file"
        />
      </div>

      <div className="upload-actions">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="button button-secondary"
        >
          Choose image
        </button>
        <button
          type="button"
          onClick={onAnalyze}
          disabled={!file}
          className="button button-primary"
        >
          Analyze image
        </button>
        {file ? (
          <button type="button" onClick={onClear} className="button-text">
            Clear selection
          </button>
        ) : null}
      </div>
    </section>
  );
}
