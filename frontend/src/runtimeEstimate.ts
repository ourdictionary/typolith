import type { EnginesInfo, LangCode, LayoutBackend, PageSummary, PowerMode } from "./types";

const STORAGE_KEY = "typolith_perf_stats_v1";

interface PerfStats {
  segmentMsPerPage: Record<string, number>;
  ocrMsPerLine: Record<string, number>;
  ocrOverheadMsPerPage: number;
  samples: Record<string, number>;
}

const DEFAULT_STATS: PerfStats = {
  segmentMsPerPage: {},
  ocrMsPerLine: {},
  ocrOverheadMsPerPage: 450,
  samples: {},
};

function loadStats(): PerfStats {
  if (typeof localStorage === "undefined") return { ...DEFAULT_STATS };
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_STATS };
    const parsed = JSON.parse(raw) as Partial<PerfStats>;
    return {
      segmentMsPerPage: parsed.segmentMsPerPage ?? {},
      ocrMsPerLine: parsed.ocrMsPerLine ?? {},
      ocrOverheadMsPerPage:
        typeof parsed.ocrOverheadMsPerPage === "number" && parsed.ocrOverheadMsPerPage > 0
          ? parsed.ocrOverheadMsPerPage
          : 450,
      samples: parsed.samples ?? {},
    };
  } catch {
    return { ...DEFAULT_STATS };
  }
}

function saveStats(stats: PerfStats): void {
  if (typeof localStorage === "undefined") return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  } catch {
    // Ignore storage quota errors
  }
}

export function modelKey(modelPath: string): string {
  const clean = modelPath.replace(/\\/g, "/");
  return clean.split("/").pop() || clean || "default";
}

function powerSpeedFactor(powerMode: PowerMode, hasGpu: boolean): number {
  if (hasGpu) return 1.0;
  if (powerMode === "quiet") return 1.55;
  if (powerMode === "max") return 0.78;
  return 1.0;
}

function hasAcceleratedOcr(engines: EnginesInfo | null): boolean {
  const providers = engines?.optical.onnx_providers ?? [];
  return providers.some((p) => p === "CUDAExecutionProvider" || p === "DmlExecutionProvider");
}

function getDevicePriors(engines: EnginesInfo | null) {
  const cores =
    typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number"
      ? navigator.hardwareConcurrency
      : 4;
  const providers = engines?.optical.onnx_providers ?? [];
  const hasGpu = providers.some(
    (p) => p === "CUDAExecutionProvider" || p === "DmlExecutionProvider"
  );

  if (hasGpu) {
    return {
      ocrMsPerLine: 22,
      ocrOverheadMsPerPage: 350,
      segmentOnnxLayout: 90,
      segmentProjection: 400,
      segmentBlla: 700,
    };
  }
  if (cores >= 8) {
    return {
      ocrMsPerLine: 55,
      ocrOverheadMsPerPage: 450,
      segmentOnnxLayout: 150,
      segmentProjection: 450,
      segmentBlla: 2500,
    };
  }
  if (cores >= 4) {
    return {
      ocrMsPerLine: 95,
      ocrOverheadMsPerPage: 600,
      segmentOnnxLayout: 250,
      segmentProjection: 750,
      segmentBlla: 4000,
    };
  }
  return {
    ocrMsPerLine: 160,
    ocrOverheadMsPerPage: 800,
    segmentOnnxLayout: 450,
    segmentProjection: 1200,
    segmentBlla: 6000,
  };
}

function resolvedBackendKey(backend: LayoutBackend, engines: EnginesInfo | null): string {
  if (backend === "onnx-layout") return "onnx-layout";
  if (backend === "blla") return "blla";
  if (backend === "projection") return "projection";
  if (engines?.layout["onnx-layout"]) return "onnx-layout";
  return engines?.layout.blla ? "blla" : "projection";
}

export function estimateSegmentSeconds(
  pageCount: number,
  backend: LayoutBackend,
  engines: EnginesInfo | null
): { seconds: number; calibrated: boolean } {
  if (pageCount <= 0) return { seconds: 0, calibrated: false };
  const stats = loadStats();
  const key = resolvedBackendKey(backend, engines);
  const measured = stats.segmentMsPerPage[key] ?? stats.segmentMsPerPage[backend];
  const sampleCount = stats.samples[`seg:${key}`] ?? stats.samples[`seg:${backend}`] ?? 0;
  const priors = getDevicePriors(engines);
  const perPageMs =
    typeof measured === "number" && measured > 0
      ? measured
      : key === "onnx-layout"
        ? priors.segmentOnnxLayout
        : key === "blla"
          ? priors.segmentBlla
          : priors.segmentProjection;
  return {
    seconds: Math.max(0.4, (pageCount * perPageMs) / 1000),
    calibrated: sampleCount > 0,
  };
}

export function estimateOcrSeconds(
  targetPages: PageSummary[],
  modelPath: string,
  engines: EnginesInfo | null,
  powerMode: PowerMode = "normal"
): { seconds: number; eligiblePages: number; totalLines: number; calibrated: boolean } {
  const eligible = targetPages.filter((p) => p.line_count > 0);
  if (eligible.length === 0) {
    return { seconds: 0, eligiblePages: 0, totalLines: 0, calibrated: false };
  }
  const totalLines = eligible.reduce((acc, p) => acc + p.line_count, 0);
  const stats = loadStats();
  const mKey = modelKey(modelPath);
  const modeKey = `${mKey}:${powerMode}`;
  const measuredModePerLine = stats.ocrMsPerLine[modeKey];
  const modeSampleCount = stats.samples[`ocr:${modeKey}`] ?? 0;
  const priors = getDevicePriors(engines);
  const hasGpu = hasAcceleratedOcr(engines);

  let perLineMs: number;
  let calibrated = false;
  if (typeof measuredModePerLine === "number" && measuredModePerLine > 0 && modeSampleCount > 0) {
    perLineMs = measuredModePerLine;
    calibrated = true;
  } else {
    const baseMeasured = stats.ocrMsPerLine[`${mKey}:normal`] ?? stats.ocrMsPerLine[mKey];
    const baseSamples = stats.samples[`ocr:${mKey}:normal`] ?? stats.samples[`ocr:${mKey}`] ?? 0;
    if (typeof baseMeasured === "number" && baseMeasured > 0 && baseSamples > 0) {
      perLineMs =
        baseMeasured * (powerSpeedFactor(powerMode, hasGpu) / powerSpeedFactor("normal", hasGpu));
    } else {
      perLineMs = priors.ocrMsPerLine * powerSpeedFactor(powerMode, hasGpu);
    }
  }

  const overheadMs =
    modeSampleCount > 0 ? stats.ocrOverheadMsPerPage : priors.ocrOverheadMsPerPage;
  const totalMs = totalLines * perLineMs + eligible.length * overheadMs;
  return {
    seconds: Math.max(0.5, totalMs / 1000),
    eligiblePages: eligible.length,
    totalLines,
    calibrated,
  };
}

export function recordSegmentSample(backend: LayoutBackend, elapsedMs: number): void {
  const clamped = Math.max(100, Math.min(30000, elapsedMs));
  const stats = loadStats();
  const count = stats.samples[`seg:${backend}`] ?? 0;
  const alpha = count < 3 ? 0.6 : 0.35;
  const prev = stats.segmentMsPerPage[backend];
  stats.segmentMsPerPage[backend] =
    typeof prev === "number" && prev > 0 ? prev * (1 - alpha) + clamped * alpha : clamped;
  stats.samples[`seg:${backend}`] = count + 1;
  saveStats(stats);
}

export function recordOcrSample(
  modelPath: string,
  lineCount: number,
  elapsedMs: number,
  powerMode: PowerMode = "normal"
): void {
  if (lineCount <= 0) return;
  const stats = loadStats();
  const mKey = modelKey(modelPath);
  const modeKey = `${mKey}:${powerMode}`;
  const count = stats.samples[`ocr:${modeKey}`] ?? 0;
  const alpha = count < 3 ? 0.6 : 0.35;
  const overhead = Math.min(stats.ocrOverheadMsPerPage, elapsedMs * 0.25);
  const perLine = Math.max(10, Math.min(1500, (elapsedMs - overhead) / lineCount));
  const prev = stats.ocrMsPerLine[modeKey];
  stats.ocrMsPerLine[modeKey] =
    typeof prev === "number" && prev > 0 ? prev * (1 - alpha) + perLine * alpha : perLine;
  stats.samples[`ocr:${modeKey}`] = count + 1;
  saveStats(stats);
}

export function formatDuration(seconds: number, lang: LangCode, approx = true): string {
  const prefix = approx ? "~" : "";
  if (seconds < 1) {
    return lang === "ru" ? "<1 с" : "<1s";
  }
  const rounded = Math.round(seconds);
  if (rounded < 60) {
    return lang === "ru" ? `${prefix}${rounded} с` : `${prefix}${rounded}s`;
  }
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins < 60) {
    if (secs === 0) {
      return lang === "ru" ? `${prefix}${mins} мин` : `${prefix}${mins}m`;
    }
    return lang === "ru" ? `${prefix}${mins} мин ${secs} с` : `${prefix}${mins}m ${secs}s`;
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return lang === "ru"
    ? `${prefix}${hrs} ч ${remMins} мин`
    : `${prefix}${hrs}h ${remMins}m`;
}
