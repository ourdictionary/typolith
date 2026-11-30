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

export function pageImageUrl(pageId: string): string {
  return apiUrl(`/api/pages/${encodeURIComponent(pageId)}/image`);
}

export function pageThumbUrl(pageId: string, maxWidth = 180): string {
  return apiUrl(`/api/pages/${encodeURIComponent(pageId)}/thumb?max_width=${maxWidth}`);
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
