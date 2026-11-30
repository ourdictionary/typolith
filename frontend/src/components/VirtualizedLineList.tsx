import { useVirtualizer } from "@tanstack/react-virtual";
import { type ReactNode, useEffect, useMemo, useRef } from "react";
import type { ColorSpan, TextLine } from "../types";

interface VirtualizedLineListProps {
  lines: TextLine[];
  selectedLineId: string | null;
  onlyFlagged: boolean;
  onToggleOnlyFlagged: (onlyFlagged: boolean) => void;
  onSelectLine: (lineId: string) => void;
}

function renderStyledLineText(text: string, styles: ColorSpan[]): ReactNode {
  if (!text) {
    return <span className="muted-placeholder">(пустая строка)</span>;
  }
  const rubricSpans = styles
    .filter((s) => s.length > 0 && s.offset < text.length)
    .slice()
    .sort((a, b) => a.offset - b.offset);

  if (rubricSpans.length === 0) {
    return text;
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < rubricSpans.length; i += 1) {
    const span = rubricSpans[i];
    const start = Math.max(cursor, span.offset);
    const end = Math.min(text.length, span.offset + span.length);
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    if (end > start) {
      parts.push(
        <span key={`rubric-${i}-${start}`} style={{ color: span.color || "#B22222", fontWeight: 600 }}>
          {text.slice(start, end)}
        </span>
      );
      cursor = end;
    }
  }
  if (cursor < text.length) {
    parts.push(text.slice(cursor));
  }
  return parts;
}

export function VirtualizedLineList({
  lines,
  selectedLineId,
  onlyFlagged,
  onToggleOnlyFlagged,
  onSelectLine,
}: VirtualizedLineListProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const visibleLines = useMemo(() => {
    if (!onlyFlagged) return lines;
    return lines.filter((l) => l.status === "low_conf" || l.status === "disagree");
  }, [lines, onlyFlagged]);

  const rowVirtualizer = useVirtualizer({
    count: visibleLines.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 48,
    overscan: 10,
  });

  useEffect(() => {
    if (!selectedLineId) return;
    const idx = visibleLines.findIndex((l) => l.id === selectedLineId);
    if (idx >= 0) {
      rowVirtualizer.scrollToIndex(idx, { align: "auto" });
    }
  }, [selectedLineId, visibleLines, rowVirtualizer]);

  return (
    <section className="line-list-pane">
      <div className="line-list-header">
        <strong>Строки ({visibleLines.length}/{lines.length})</strong>
        <div className="filter-pills">
          <button
            type="button"
            className={!onlyFlagged ? "filter-pill active" : "filter-pill"}
            onClick={() => onToggleOnlyFlagged(false)}
          >
            Все
          </button>
          <button
            type="button"
            className={onlyFlagged ? "filter-pill active" : "filter-pill"}
            onClick={() => onToggleOnlyFlagged(true)}
          >
            Спорные
          </button>
        </div>
      </div>

      <div ref={scrollRef} className="line-list-scroll">
        {visibleLines.length === 0 ? (
          <div className="line-list-empty">
            {lines.length === 0
              ? "Нет сегментированных строк. Нажмите «Сегментировать»."
              : "Спорных строк на этой странице нет."}
          </div>
        ) : (
          <div
            style={{
              height: `${rowVirtualizer.getTotalSize()}px`,
              width: "100%",
              position: "relative",
            }}
          >
            {rowVirtualizer.getVirtualItems().map((vRow) => {
              const item = visibleLines[vRow.index];
              const isSelected = item.id === selectedLineId;
              return (
                <div
                  key={item.id}
                  onClick={() => onSelectLine(item.id)}
                  className={isSelected ? "line-row active" : "line-row"}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: `${vRow.size}px`,
                    transform: `translateY(${vRow.start}px)`,
                  }}
                >
                  <div className="line-row-top">
                    <span className="line-id">{item.id}</span>
                    <span className={`badge status-${item.status}`}>{item.status}</span>
                    {item.conf !== null && (
                      <span className="conf-mini">{(item.conf * 100).toFixed(0)}%</span>
                    )}
                  </div>
                  <div className="line-row-text">
                    {renderStyledLineText(item.text, item.styles)}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
