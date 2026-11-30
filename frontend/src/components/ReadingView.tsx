import { Check, Copy } from "lucide-react";
import { useState } from "react";
import type { Messages } from "../i18n";
import type { Page } from "../types";
import { renderStyledLineText } from "./VirtualizedLineList";

interface ReadingViewProps {
  page: Page | null;
  selectedLineId: string | null;
  t: Messages;
  onSelectLine: (lineId: string) => void;
  onCopySuccess: (msg: string) => void;
}

export function ReadingView({
  page,
  selectedLineId,
  t,
  onSelectLine,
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
    await navigator.clipboard.writeText(allText);
    setCopied(true);
    onCopySuccess(t.copiedNotice);
    window.setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="reading-view">
      <div className="reading-header">
        <div>
          <strong className="mono-num">{page.id}</strong>
          <span className="muted mono-num"> · {page.regions.length} reg.</span>
        </div>
        <button type="button" className="tb-btn" disabled={!allText} onClick={() => void handleCopy()}>
          {copied ? <Check size={14} /> : <Copy size={14} />}
          <span>{t.copyPageText}</span>
        </button>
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
                  className={
                    line.id === selectedLineId ? "reading-line selected archival-text" : "reading-line archival-text"
                  }
                >
                  <span className={`reading-gutter status-${line.status} mono-num`}>
                    {line.reading_order + 1}
                  </span>
                  <span className="reading-line-body">
                    {renderStyledLineText(line.text, line.styles)}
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
