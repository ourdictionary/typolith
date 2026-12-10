import type { CanvasImageView } from "./types";

/**
 * Transport adapter isolating backend HTTP/asset calls so the exact same React UI
 * runs over localhost FastAPI or inside a desktop wrapper.
 */
const DEFAULT_API_BASE = "";

export function getApiBase(): string {
  const custom = (window as unknown as { __TYPOLITH_API__?: string }).__TYPOLITH_API__;
  return custom ?? DEFAULT_API_BASE;
}

export function apiUrl(path: string): string {
  return `${getApiBase()}${path}`;
}

export function pageImageUrl(
  pageId: string,
  view: CanvasImageView = "auto",
  version?: number | string
): string {
  const base = `/api/pages/${encodeURIComponent(pageId)}/image?view=${encodeURIComponent(view)}`;
  return apiUrl(
    version !== undefined && version !== ""
      ? `${base}&v=${encodeURIComponent(String(version))}`
      : base
  );
}

export function pageThumbUrl(
  pageId: string,
  maxWidth = 180,
  version?: number | string
): string {
  const base = `/api/pages/${encodeURIComponent(pageId)}/thumb?max_width=${maxWidth}`;
  return apiUrl(
    version !== undefined && version !== ""
      ? `${base}&v=${encodeURIComponent(String(version))}`
      : base
  );
}

export function lineCropUrl(
  pageId: string,
  lineId: string,
  pad = 8,
  version?: string
): string {
  const base = `/api/pages/${encodeURIComponent(pageId)}/lines/${encodeURIComponent(lineId)}/crop?pad=${pad}`;
  return apiUrl(version ? `${base}&v=${encodeURIComponent(version)}` : base);
}

export function wordCropUrl(
  pageId: string,
  lineId: string,
  start: number,
  end: number,
  padX = 14,
  padY = 8,
  version?: string | number
): string {
  const base = `/api/pages/${encodeURIComponent(pageId)}/lines/${encodeURIComponent(lineId)}/word-crop?start=${start}&end=${end}&pad_x=${padX}&pad_y=${padY}`;
  return apiUrl(
    version !== undefined && version !== ""
      ? `${base}&v=${encodeURIComponent(String(version))}`
      : base
  );
}
