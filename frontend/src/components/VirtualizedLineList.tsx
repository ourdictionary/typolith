import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, ArrowUp, ArrowUpDown, CheckCheck, ScanText } from "lucide-react";
import { type CSSProperties, type ReactNode, useEffect, useMemo, useRef } from "react";
import type { Messages } from "../i18n";
import type { ColorSpan, FlaggedSortMode, TextLine } from "../types";

interface VirtualizedLineListProps {
  lines: TextLine[];
  selectedLineId: string | null;
  onlyFlagged: boolean;
  flaggedSort: FlaggedSortMode;
  verifiableCount?: number;
  busy?: boolean;
  t: Messages;
  onToggleOnlyFlagged: (onlyFlagged: boolean) => void;
  onToggleFlaggedSort: () => void;
  onSelectLine: (lineId: string) => void;
  onReorderLine: (lineId: string, direction: "up" | "down") => Promise<void>;
  onVerifyPage: () => Promise<void>;
  onSegmentCurrent?: () => void;
}

export function renderStyledLineText(
  text: string,
  styles: ColorSpan[],
  emptyLabel = "(empty line)"
): ReactNode {
  if (!text) {
    return <span className="muted-placeholder">{emptyLabel}</span>;
  }
  const activeSpans = styles
    .filter((s) => s.length > 0 && s.offset < text.length)
    .slice()
    .sort((a, b) => a.offset - b.offset);

  if (activeSpans.length === 0) {
    return text;
  }

  const parts: ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < activeSpans.length; i += 1) {
    const span = activeSpans[i];
    const start = Math.max(cursor, span.offset);
    const end = Math.min(text.length, span.offset + span.length);
    if (start > cursor) {
      parts.push(text.slice(cursor, start));
    }
    if (end > start) {
      let spanStyle: CSSProperties | undefined;
      let spanClass = "";
      if (span.kind === "italic") {
        spanStyle = { fontStyle: "italic" };
      } else if (span.kind === "bold") {
        spanStyle = { fontWeight: 700 };
      } else if (span.kind === "spaced") {
        spanStyle = { letterSpacing: "0.14em" };
      } else if (span.kind === "greek" || span.kind === "latin" || span.kind === "cs") {
        spanClass = `span-script-${span.kind}`;
      } else {
        spanStyle = { color: span.color || "var(--rubric)", fontWeight: 600 };
      }
      parts.push(
        <span key={`span-${i}-${start}`} className={spanClass || undefined} style={spanStyle}>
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
  flaggedSort,
  verifiableCount = 0,
  busy = false,
  t,
  onToggleOnlyFlagged,
  onToggleFlaggedSort,
  onSelectLine,
  onReorderLine,
  onVerifyPage,
  onSegmentCurrent,
}: VirtualizedLineListProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const visibleLines = useMemo(() => {
    if (!onlyFlagged) return lines;
    const flagged = lines.filter((l) => l.status === "low_conf" || l.status === "disagree");
    if (flaggedSort !== "worst") return flagged;
    return flagged.slice().sort((a, b) => {
      const rankA = a.status === "disagree" ? 0 : 1;
      const rankB = b.status === "disagree" ? 0 : 1;
      if (rankA !== rankB) return rankA - rankB;
      const confA = a.conf ?? 0;
      const confB = b.conf ?? 0;
      if (confA !== confB) return confA - confB;
      return a.reading_order - b.reading_order;
    });
  }, [lines, onlyFlagged, flaggedSort]);

  const rowVirtualizer = useVirtualizer({
    count: visibleLines.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 64,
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
      <div className="line-list-title-row">
        <span className="line-list-title">
          {t.linesHeader}{" "}
          <span className="mono-num muted">
            {visibleLines.length}/{lines.length}
          </span>
        </span>
        {verifiableCount > 0 && (
          <button
            type="button"
            className="mini-action-btn verify-batch-btn"
            disabled={busy}
            onClick={() => void onVerifyPage()}
            title={t.verifyPageConfirmTitle}
          >
            <CheckCheck size={14} />
            <span>{t.verifyPageBtn}</span>
          </button>
        )}
      </div>

      <div className="line-list-controls">
        <div className="filter-pills">
          <button
            type="button"
            className={!onlyFlagged ? "filter-pill active" : "filter-pill"}
            onClick={() => onToggleOnlyFlagged(false)}
          >
            {t.linesAll}
          </button>
          <button
            type="button"
            className={onlyFlagged ? "filter-pill active" : "filter-pill"}
            onClick={() => onToggleOnlyFlagged(true)}
          >
            {t.linesFlagged}
          </button>
        </div>
        {onlyFlagged && (
          <button
            type="button"
            className={
              flaggedSort === "worst" ? "mini-action-btn sort-toggle-btn active" : "mini-action-btn sort-toggle-btn"
            }
            onClick={onToggleFlaggedSort}
            title={flaggedSort === "worst" ? t.sortWorst : t.sortOrder}
          >
            <ArrowUpDown size={13} />
            <span>{flaggedSort === "worst" ? t.sortWorst : t.sortOrder}</span>
          </button>
        )}
      </div>

      <div ref={scrollRef} className="line-list-scroll">
        {visibleLines.length === 0 ? (
          <div className="line-list-empty">
            <p>{lines.length === 0 ? t.noLinesSegmented : t.noFlaggedOnPage}</p>
            {lines.length === 0 && onSegmentCurrent && (
              <button
                type="button"
                className="btn-primary"
                disabled={busy}
                onClick={onSegmentCurrent}
              >
                <ScanText size={16} />
                <span>{t.segmentNowBtn}</span>
              </button>
            )}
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
              if (!item) return null;
              const isSelected = item.id === selectedLineId;
              const shortId = item.id.includes("_") ? item.id.split("_").pop() : item.id;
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
                    <span className={`status-dot status-${item.status}`} />
                    <span className="line-num mono-num">#{item.reading_order + 1}</span>
                    <span className="line-id mono-num">{shortId}</span>
                    {item.styles.length > 0 && <span className="rubric-dot" title={t.rubricCount} />}
                    {isSelected && !onlyFlagged && (
                      <div className="line-reorder-group">
                        <button
                          type="button"
                          className="tiny-icon-btn"
                          disabled={vRow.index === 0 || busy}
                          onClick={(e) => {
                            e.stopPropagation();
                            void onReorderLine(item.id, "up");
                          }}
                          title={t.moveLineUp}
                          aria-label={t.moveLineUp}
                        >
                          <ArrowUp size={12} />
                        </button>
                        <button
                          type="button"
                          className="tiny-icon-btn"
                          disabled={vRow.index >= lines.length - 1 || busy}
                          onClick={(e) => {
                            e.stopPropagation();
                            void onReorderLine(item.id, "down");
                          }}
                          title={t.moveLineDown}
                          aria-label={t.moveLineDown}
                        >
                          <ArrowDown size={12} />
                        </button>
                      </div>
                    )}
                    {item.conf !== null && (
                      <span className="conf-mini mono-num">{(item.conf * 100).toFixed(0)}%</span>
                    )}
                  </div>
                  <div className="line-row-text archival-text">
                    {renderStyledLineText(item.text, item.styles, t.emptyLinePlaceholder)}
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
