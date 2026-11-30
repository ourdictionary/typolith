export type Point = [number, number];
export type LineStatus = "ok" | "low_conf" | "disagree" | "verified";
export type PageStatus = "new" | "segmented" | "ocr" | "verified";
export type LayoutBackend = "auto" | "projection" | "blla";

export interface ColorSpan {
  offset: number;
  length: number;
  color: string;
  kind: "rubric" | "bold" | "italic" | "cs";
}

export interface Hypothesis {
  source: "active" | "optical" | "vlm" | "manual";
  text: string;
  conf: number | null;
  model_id: string | null;
}

export interface TextLine {
  id: string;
  reading_order: number;
  baseline: Point[];
  polygon: Point[];
  raw_polygon: Point[] | null;
  text: string;
  conf: number | null;
  status: LineStatus;
  hypotheses: Hypothesis[];
  styles: ColorSpan[];
}

export interface TextRegion {
  id: string;
  reading_order: number;
  region_type: string;
  polygon: Point[];
  lines: TextLine[];
}

export interface Page {
  id: string;
  index: number;
  image_filename: string;
  width: number;
  height: number;
  regions: TextRegion[];
  status: PageStatus;
}

export interface PageSummary {
  id: string;
  page_index: number;
  image_filename: string;
  width: number;
  height: number;
  status: PageStatus;
  line_count: number;
  flagged_count: number;
  verified_count: number;
}

export interface ProjectStats {
  pages: number;
  lines: number;
  flagged: number;
  verified: number;
  disagree: number;
  low_conf: number;
}

export interface ProjectInfo {
  manifest: {
    version: string;
    name: string;
    script_profile: string;
    raise_top_px: number;
    pages: string[];
  };
  stats: ProjectStats;
  root: string;
}

export interface SearchHit {
  page_id: string;
  line_id: string;
  page_index: number;
  reading_order: number;
  text: string;
  conf: number | null;
  status: LineStatus;
}

export interface RegistryModelEntry {
  id: string;
  title: string;
  script_profile: string;
  format: string;
  raise_top_px: number;
  notes?: string;
}

export interface EnginesInfo {
  layout: {
    projection: boolean;
    blla: boolean;
  };
  optical: {
    onnxruntime: boolean;
    onnx_providers: string[];
    kraken: boolean;
  };
  registry: {
    version?: string;
    models: RegistryModelEntry[];
  };
  local_models: string[];
}

export interface SegmentResponse {
  page: Page;
  engine: string;
  stats: ProjectStats;
}

export interface RecognizeResponse {
  page: Page;
  engine: string;
  stats: ProjectStats;
}

export interface VerifyReport {
  total: number;
  routed: number;
  skipped_verified: number;
  skipped_ok: number;
  disagree: number;
  agreed: number;
}

export interface VerifyResponse {
  page: Page;
  report: VerifyReport;
  stats: ProjectStats;
}

export type ExportFormat =
  | "pdf"
  | "alto"
  | "docx"
  | "markdown"
  | "pagexml"
  | "train-bundle";
