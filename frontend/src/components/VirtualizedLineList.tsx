import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, ArrowUp, ArrowUpDown, CheckCheck, PanelRightClose, PanelRightOpen, ScanText } from "lucide-react";
import { type CSSProperties, type ReactNode, useEffect, useMemo, useRef } from "react";
import type { Messages } from "../i18n";
import type { ColorSpan, FlaggedSortMode, ReviewSpan, ReviewSpanSeverity, TextLine } from "../types";
import { splitScriptRuns } from "../utils/scriptShaping";

interface VirtualizedLineListProps {
  lines: TextLine[];
  selectedLineId: string | null;
  onlyFlagged: boolean;
  flaggedSort: FlaggedSortMode;
  showMinorReviews?: boolean;
  verifiableCount?: number;
  busy?: boolean;
  collapsed?: boolean;
  t: Messages;
  onToggleOnlyFlagged: (onlyFlagged: boolean) => void;
  onToggleFlaggedSort: () => void;
  onToggleShowMinorReviews?: () => void;
  onToggleCollapse?: () => void;
  onSelectLine: (lineId: string) => void;
  onReorderLine: (lineId: string, direction: "up" | "down") => Promise<void>;
  onVerifyPage: () => Promise<void>;
  onSegmentCurrent?: () => void;
}

const STANDARD_RUBRIC_COLORS = new Set(["#a92626", "#b22222", "#8b261d"]);

function renderShapedText(chunk: string, keyPrefix: string): ReactNode {
  const runs = splitScriptRuns(chunk);
  if (runs.length === 0) return chunk;
  if (runs.length === 1 && runs[0].script === "default") return chunk;
  return runs.map((r, idx) => {
    if (r.script === "cs") {
      return (
        <span key={`${keyPrefix}-cs-${idx}`} className="cs-shaped-word">
          {r.text}
        </span>
      );
    }
    if (r.script === "greek") {
      return (
        <span key={`${keyPrefix}-grk-${idx}`} className="greek-shaped-word">
          {r.text}
        </span>
      );
    }
    return r.text;
  });
}

export function renderStyledLineText(
  text: string,
  styles: ColorSpan[],
  emptyLabel = "(empty line)",
  reviewSpans: ReviewSpan[] = [],
  showMinorReviews = true
): ReactNode {
  if (!text) {
    return <span className="muted-placeholder">{emptyLabel}</span>;
  }
  const activeStyles = styles
    .filter((s) => s.length > 0 && s.offset < text.length)
    .slice()
    .sort((a, b) => a.offset - b.offset);

  const activeReviews = reviewSpans
    .filter((s) => s.length > 0 && s.offset < text.length && (showMinorReviews || s.severity !== "minor"))
    .slice()
    .sort((a, b) => a.offset - b.offset);

  if (activeStyles.length === 0 && activeReviews.length === 0) {
    return renderShapedText(text, "plain");
  }

  const cuts = new Set<number>([0, text.length]);
  for (const s of activeStyles) {
    cuts.add(Math.max(0, Math.min(text.length, s.offset)));
    cuts.add(Math.max(0, Math.min(text.length, s.offset + s.length)));
  }
  for (const r of activeReviews) {
    cuts.add(Math.max(0, Math.min(text.length, r.offset)));
    cuts.add(Math.max(0, Math.min(text.length, r.offset + r.length)));
  }
  const sortedCuts = Array.from(cuts).sort((a, b) => a - b);

  const parts: ReactNode[] = [];
  for (let idx = 0; idx < sortedCuts.length - 1; idx += 1) {
    const start = sortedCuts[idx];
    const end = sortedCuts[idx + 1];
    if (end <= start) continue;

    const matchStyle = activeStyles.find((s) => s.offset <= start && s.offset + s.length >= end);
    let revSev: ReviewSpanSeverity | null = null;
    for (const r of activeReviews) {
      if (r.offset <= start && r.offset + r.length >= end) {
        if (r.severity === "letter" || revSev === null) {
          revSev = r.severity;
        }
      }
    }

    const chunk = text.slice(start, end);
    if (!matchStyle && !revSev) {
      parts.push(renderShapedText(chunk, `seg-${idx}-${start}`));
      continue;
    }

    let spanStyle: CSSProperties | undefined;
    const classes: string[] = [];
    if (matchStyle) {
      if (matchStyle.kind === "italic") {
        spanStyle = { fontStyle: "italic" };
      } else if (matchStyle.kind === "bold") {
        spanStyle = { fontWeight: 700 };
      } else if (matchStyle.kind === "spaced") {
        spanStyle = { letterSpacing: "0.14em" };
      } else if (matchStyle.kind === "superscript") {
        spanStyle = { verticalAlign: "super", fontSize: "0.78em" };
      } else if (matchStyle.kind === "greek" || matchStyle.kind === "latin" || matchStyle.kind === "cs") {
        classes.push(`span-script-${matchStyle.kind}`);
      } else {
        const rawCol = (matchStyle.color || "").trim().toLowerCase();
        const rubricColor =
          !rawCol || STANDARD_RUBRIC_COLORS.has(rawCol) ? "var(--rubric)" : matchStyle.color;
        spanStyle = { color: rubricColor, fontWeight: 600 };
      }
    }
    if (revSev === "letter") {
      classes.push("review-span-letter");
    } else if (revSev === "minor") {
      classes.push("review-span-minor");
    }

    const inner =
      matchStyle && (matchStyle.kind === "cs" || matchStyle.kind === "greek")
        ? chunk
        : renderShapedText(chunk, `sp-${idx}-${start}`);
    parts.push(
      <span
        key={`span-${idx}-${start}`}
        className={classes.length > 0 ? classes.join(" ") : undefined}
        style={spanStyle}
      >
        {inner}
      </span>
    );
  }
  return parts;
}

export function VirtualizedLineList({
  lines,
  selectedLineId,
  onlyFlagged,
  flaggedSort,
  showMinorReviews = true,
  verifiableCount = 0,
  busy = false,
  collapsed = false,
  t,
  onToggleOnlyFlagged,
  onToggleFlaggedSort,
  onToggleShowMinorReviews,
  onToggleCollapse,
  onSelectLine,
  onReorderLine,
  onVerifyPage,
  onSegmentCurrent,
}: VirtualizedLineListProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const hasMinorReviews = useMemo(
    () => lines.some((l) => (l.review_spans ?? []).some((s) => s.severity === "minor")),
    [lines]
  );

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

  if (collapsed && onToggleCollapse) {
    return (
      <section className="line-list-pane collapsed">
        <button
          type="button"
          className="tb-icon-btn sidebar-expand-btn"
          onClick={onToggleCollapse}
          data-tooltip={t.expandLineList}
          aria-label={t.expandLineList}
        >
          <PanelRightOpen size={17} />
        </button>
        <span className="collapsed-page-tag mono-num">{lines.length}</span>
      </section>
    );
  }

  return (
    <section className="line-list-pane">
      <div className="line-list-title-row">
        <span className="line-list-title">
          {t.linesHeader}{" "}
          <span className="mono-num muted">
            {visibleLines.length}/{lines.length}
          </span>
        </span>
        <div className="line-list-header-right">
          {verifiableCount > 0 && (
            <button
              type="button"
              className="mini-action-btn verify-batch-btn"
              disabled={busy}
              onClick={() => void onVerifyPage()}
              data-tooltip={t.verifyPageConfirmTitle}
            >
              <CheckCheck size={14} />
              <span>{t.verifyPageBtn}</span>
            </button>
          )}
          {onToggleCollapse && (
            <button
              type="button"
              className="mini-icon"
              onClick={onToggleCollapse}
              data-tooltip={t.collapseLineList}
              aria-label={t.collapseLineList}
            >
              <PanelRightClose size={15} />
            </button>
          )}
        </div>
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
            data-tooltip={t.sortToggleTip}
          >
            <ArrowUpDown size={13} />
            <span>{flaggedSort === "worst" ? t.sortWorst : t.sortOrder}</span>
          </button>
        )}
        {hasMinorReviews && onToggleShowMinorReviews && (
          <button
            type="button"
            className={showMinorReviews ? "mini-action-btn active" : "mini-action-btn"}
            onClick={onToggleShowMinorReviews}
            data-tooltip={t.showMinorReviewsTitle}
          >
            <span>{t.showMinorReviewsBtn}</span>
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
              const hasRubric = item.styles.some((s) => s.kind === "rubric");
              const hasOtherStyle = item.styles.some((s) => s.kind !== "rubric");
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
                    {hasRubric && <span className="rubric-dot" data-tooltip={t.rubricCount} />}
                    {hasOtherStyle && <span className="style-dot" data-tooltip={t.stylesCount} />}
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
                          data-tooltip={t.moveLineUp}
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
                          data-tooltip={t.moveLineDown}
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
                    {renderStyledLineText(
                      item.text,
                      item.styles,
                      t.emptyLinePlaceholder,
                      item.review_spans ?? [],
                      showMinorReviews
                    )}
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
