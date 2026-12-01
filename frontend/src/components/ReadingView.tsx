import { Check, ChevronLeft, ChevronRight, Copy } from "lucide-react";
import { useState } from "react";
import type { Messages } from "../i18n";
import type { Page } from "../types";
import { renderStyledLineText } from "./VirtualizedLineList";

interface ReadingViewProps {
  page: Page | null;
  pageIndex: number;
  totalPages: number;
  editorFontSize: number;
  selectedLineId: string | null;
  t: Messages;
  onChangeFontSize: (delta: number) => void;
  onPrevPage: () => void;
  onNextPage: () => void;
  onSelectLine: (lineId: string) => void;
  onOpenLineInStudio?: (lineId: string) => void;
  onCopySuccess: (msg: string) => void;
}

export function ReadingView({
  page,
  pageIndex,
  totalPages,
  editorFontSize,
  selectedLineId,
  t,
  onChangeFontSize,
  onPrevPage,
  onNextPage,
  onSelectLine,
  onOpenLineInStudio,
  onCopySuccess,
}: ReadingViewProps) {
  const [copied, setCopied] = useState(false);

  if (!page) {
    return (
      <div className="empty-pane">
        <h3>{t.noPagesTitle}</h3>
        <p>{t.noPagesHint}</p>
      </div>
    );
  }

  const allText = page.regions
    .map((r) => r.lines.map((l) => l.text).filter(Boolean).join("\n"))
    .filter(Boolean)
    .join("\n\n");

  async function handleCopy() {
    if (!allText) return;
    try {
      await navigator.clipboard.writeText(allText);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = allText;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    onCopySuccess(t.copiedNotice);
    window.setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="reading-view">
      <div className="reading-header">
        <div className="reading-header-left">
          <div className="pager-group">
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex <= 0}
              onClick={onPrevPage}
              title={t.prevPage}
              aria-label={t.prevPage}
            >
              <ChevronLeft size={16} />
            </button>
            <span className="pager-counter mono-num">
              {pageIndex >= 0 ? pageIndex + 1 : 1}/{Math.max(1, totalPages)}
            </span>
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex < 0 || pageIndex >= totalPages - 1}
              onClick={onNextPage}
              title={t.nextPage}
              aria-label={t.nextPage}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          <strong className="mono-num">{page.id}</strong>
          <span className="muted mono-num"> · {page.regions.length} reg.</span>
        </div>
        <div className="reading-header-actions">
          <button
            type="button"
            className="mini-action-btn"
            onClick={() => onChangeFontSize(-2)}
            disabled={editorFontSize <= 17}
            title={t.fontSmaller}
          >
            <span>A−</span>
          </button>
          <button
            type="button"
            className="mini-action-btn"
            onClick={() => onChangeFontSize(2)}
            disabled={editorFontSize >= 30}
            title={t.fontLarger}
          >
            <span>A+</span>
          </button>
          <button type="button" className="tb-btn" disabled={!allText} onClick={() => void handleCopy()}>
            {copied ? <Check size={15} /> : <Copy size={15} />}
            <span>{t.copyPageText}</span>
          </button>
        </div>
      </div>

      <article className="reading-sheet">
        {!allText ? (
          <p className="reading-empty">{t.readingEmpty}</p>
        ) : (
          page.regions.map((reg) => (
            <section key={reg.id} className="reading-region">
              {reg.lines.map((line) => (
                <div
                  key={line.id}
                  onClick={() => onSelectLine(line.id)}
                  onDoubleClick={() => onOpenLineInStudio?.(line.id)}
                  title={onOpenLineInStudio ? t.readingDoubleClickHint : undefined}
                  className={
                    line.id === selectedLineId ? "reading-line selected archival-text" : "reading-line archival-text"
                  }
                >
                  <span className={`reading-gutter status-${line.status} mono-num`}>
                    {line.reading_order + 1}
                  </span>
                  <span className="reading-line-body">
                    {renderStyledLineText(line.text, line.styles, t.emptyLinePlaceholder)}
                  </span>
                </div>
              ))}
            </section>
          ))
        )}
      </article>
    </div>
  );
}
