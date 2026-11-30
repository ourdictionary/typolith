import { useEffect, useRef, useState } from "react";
import { pageImageUrl } from "../platform";
import type { LineStatus, Page, Point, TextLine } from "../types";

interface PageCanvasProps {
  page: Page | null;
  selectedLineId: string | null;
  onSelectLine: (lineId: string) => void;
}

const STATUS_STYLE: Record<LineStatus, { stroke: string; fill: string }> = {
  ok: { stroke: "rgba(37, 99, 235, 0.45)", fill: "rgba(37, 99, 235, 0.06)" },
  low_conf: { stroke: "rgba(217, 119, 6, 0.85)", fill: "rgba(245, 158, 11, 0.14)" },
  disagree: { stroke: "rgba(220, 38, 38, 0.90)", fill: "rgba(239, 68, 68, 0.16)" },
  verified: { stroke: "rgba(22, 163, 74, 0.70)", fill: "rgba(34, 197, 94, 0.10)" },
};

function pointInPolygon(x: number, y: number, poly: Point[]): boolean {
  if (poly.length < 3) return false;
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersect = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function PageCanvas({ page, selectedLineId, onSelectLine }: PageCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [bitmap, setBitmap] = useState<ImageBitmap | null>(null);
  const [zoom, setZoom] = useState<number>(1.0);

  useEffect(() => {
    let cancelled = false;
    let currentBitmap: ImageBitmap | null = null;
    if (!page) {
      setBitmap(null);
      return;
    }
    fetch(pageImageUrl(page.id))
      .then((res) => res.blob())
      .then((blob) => createImageBitmap(blob))
      .then((bmp) => {
        if (cancelled) {
          bmp.close();
          return;
        }
        currentBitmap = bmp;
        setBitmap(bmp);
      })
      .catch(() => {
        if (!cancelled) setBitmap(null);
      });
    return () => {
      cancelled = true;
      currentBitmap?.close();
    };
  }, [page?.id]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !page || !bitmap) return;
    const width = Math.max(1, Math.round(page.width * zoom));
    const height = Math.max(1, Math.round(page.height * zoom));
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(bitmap, 0, 0, width, height);
    ctx.save();
    ctx.scale(zoom, zoom);

    for (const region of page.regions) {
      for (const line of region.lines) {
        if (line.polygon.length < 2) continue;
        const isSelected = line.id === selectedLineId;
        const palette = STATUS_STYLE[line.status] ?? STATUS_STYLE.ok;
        ctx.beginPath();
        ctx.moveTo(line.polygon[0][0], line.polygon[0][1]);
        for (let i = 1; i < line.polygon.length; i++) {
          ctx.lineTo(line.polygon[i][0], line.polygon[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = isSelected ? "rgba(59, 130, 246, 0.24)" : palette.fill;
        ctx.fill();
        ctx.lineWidth = isSelected ? 3 / zoom : 1.5 / zoom;
        ctx.strokeStyle = isSelected ? "#1d4ed8" : palette.stroke;
        ctx.stroke();
      }
    }
    ctx.restore();
  }, [page, bitmap, selectedLineId, zoom]);

  function handleCanvasClick(evt: React.MouseEvent<HTMLCanvasElement>) {
    if (!page || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = (evt.clientX - rect.left) / zoom;
    const y = (evt.clientY - rect.top) / zoom;
    const allLines: TextLine[] = page.regions.flatMap((r) => r.lines);
    for (const line of allLines) {
      if (pointInPolygon(x, y, line.polygon)) {
        onSelectLine(line.id);
        return;
      }
    }
  }

  if (!page) {
    return <div className="empty-pane">Выберите или импортируйте страницу</div>;
  }

  return (
    <div className="canvas-pane">
      <div className="canvas-toolbar">
        <span>
          Страница <strong>{page.id}</strong> ({page.width}×{page.height})
        </span>
        <div className="zoom-controls">
          <button type="button" onClick={() => setZoom((z) => Math.max(0.25, +(z - 0.15).toFixed(2)))}>
            −
          </button>
          <span>{Math.round(zoom * 100)}%</span>
          <button type="button" onClick={() => setZoom((z) => Math.min(3.0, +(z + 0.15).toFixed(2)))}>
            +
          </button>
          <button type="button" onClick={() => setZoom(1.0)}>
            100%
          </button>
        </div>
      </div>
      <div className="canvas-scroll">
        <canvas ref={canvasRef} onClick={handleCanvasClick} className="page-canvas" />
      </div>
    </div>
  );
}
