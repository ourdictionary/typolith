export type Point = [number, number];
export type LineStatus = "ok" | "low_conf" | "disagree" | "verified";
export type PageStatus = "new" | "segmented" | "ocr" | "verified";
export type LayoutBackend = "auto" | "projection" | "blla";
export type ScriptProfile = "cu-synodal" | "pre-1918" | "belarusian-hist" | "polytonic";
export type FlaggedSortMode = "order" | "worst";
export type WorkspaceMode = "studio" | "focus" | "reading";
export type CanvasTool = "select" | "edit" | "draw";
export type ThemeMode = "light" | "dark" | "slovesitsa";
export type LangCode = "ru" | "en";
export type FontPreset = "auto" | "academic" | "slavonic" | "sans" | "mono";
export type PowerMode = "quiet" | "normal" | "max";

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

export interface ProjectManifest {
  version: string;
  name: string;
  script_profile: string;
  raise_top_px: number;
  auto_raise_top?: boolean;
  pages: string[];
}

export interface ProjectInfo {
  manifest: ProjectManifest;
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

export interface RegistryFileSpec {
  filename: string;
  mirrors: string[];
  sha256?: string;
  size_bytes?: number | null;
}

export interface RegistryMetrics {
  cer_label?: string | null;
  cer_label_ru?: string | null;
  speed_label?: string | null;
  speed_label_ru?: string | null;
}

export interface RegistryModelEntry {
  id: string;
  title: string;
  title_ru?: string | null;
  tagline?: string | null;
  tagline_ru?: string | null;
  description?: string | null;
  description_ru?: string | null;
  script_profile: string;
  format: string;
  status?: "available" | "coming_soon";
  recommended?: boolean;
  raise_top_px: number;
  size_mb?: number | null;
  license?: string | null;
  source_url?: string | null;
  source_repo?: string | null;
  local_filename?: string | null;
  files?: RegistryFileSpec[];
  metrics?: RegistryMetrics | null;
  notes?: string | null;
  notes_ru?: string | null;
  installed?: boolean;
  installed_path?: string | null;
  downloadable?: boolean;
}

export interface ModelInstallJob {
  job_id: string;
  model_id: string;
  scope: "shared" | "project";
  status: "queued" | "downloading" | "verifying" | "installed" | "error";
  progress: number;
  bytes_downloaded: number;
  bytes_total: number;
  current_file: string | null;
  files_completed: number;
  files_total: number;
  active_mirror: string | null;
  installed_path: string | null;
  saved_files: string[];
  error: string | null;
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

export interface BatchResponse {
  processed: number;
  skipped: number;
  total_lines: number;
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

export interface AlphabetCharCount {
  char: string;
  count: number;
  codepoint: string;
}

export interface AlphabetMissingChar {
  char: string;
  codepoint: string;
}

export interface AlphabetCoverage {
  unique_chars: number;
  ready_chars: number;
  min_recommended: number;
  rare_chars: AlphabetCharCount[];
  rare_chars_truncated: number;
  missing_profile_chars: AlphabetMissingChar[];
}

export interface TrainPreview {
  eligible_pages: number;
  eligible_lines: number;
  train_pages: string[];
  val_pages: string[];
  train_lines: number;
  val_lines: number;
  only_verified: boolean;
  val_ratio: number;
  warning: string | null;
  alphabet_coverage?: AlphabetCoverage;
}

export type QaIssueKind =
  | "latin_homoglyph"
  | "dangling_combining"
  | "empty_line"
  | "stub_line"
  | "unsegmented_page";

export interface QaIssue {
  kind: QaIssueKind;
  severity: "error" | "warning" | "info";
  page_id: string;
  line_id: string | null;
  reading_order: number | null;
  detail: string;
  text: string;
}

export interface QaReport {
  summary: {
    pages_scanned: number;
    lines_scanned: number;
    total: number;
    by_kind: Record<QaIssueKind, number>;
  };
  issues: QaIssue[];
  truncated: number;
}

export type ExportFormat =
  | "pdf"
  | "alto"
  | "tei"
  | "docx"
  | "markdown"
  | "pagexml"
  | "train-bundle";

export interface ReplacePreviewItem {
  page_id: string;
  line_id: string;
  status: LineStatus;
  before: string;
  after: string;
}

export interface ReplaceResponse {
  dry_run: boolean;
  matched_lines: number;
  total_replacements: number;
  pages_affected: number;
  skipped_verified: number;
  previews: ReplacePreviewItem[];
  truncated_previews: number;
  stats: ProjectStats;
}
