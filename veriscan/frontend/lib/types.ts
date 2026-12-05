export interface ClassProbability {
  label: string;
  probability: number;
}

export interface MetadataHint {
  field: string;
  keyword: string;
  value: string;
}

export interface MetadataSummary {
  format: string;
  width: number;
  height: number;
  mode: string;
  size_bytes: number;
  sha256: string;
  has_exif: boolean;
  gps_present: boolean;
  has_icc_profile: boolean;
  exif: Record<string, string>;
  hints: MetadataHint[];
  observations: string[];
}

export interface ValidationMetrics {
  accuracy?: number;
  macro_f1?: number;
  per_class?: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
}

export interface ModelSummary {
  name: string;
  checkpoint: string;
  image_size: number;
  device: string;
  class_names: string[];
  loaded: boolean;
  validation_metrics: ValidationMetrics | null;
}

export interface PredictionResponse {
  job_id: string;
  created_at: string;
  filename: string;
  label: string;
  confidence: number;
  probabilities: ClassProbability[];
  top_two: ClassProbability[];
  heatmap_url: string;
  preview_url: string;
  report_url: string;
  metadata: MetadataSummary;
  model: ModelSummary;
  elapsed_ms: number;
  limitations: string[];
  disclaimer: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  model_loaded: boolean;
  device: string;
  checkpoint: string;
}
