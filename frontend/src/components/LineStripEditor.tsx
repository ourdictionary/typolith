import { useEffect, useState } from "react";
import { lineCropUrl } from "../platform";
import type { LineStatus, TextLine } from "../types";

interface LineStripEditorProps {
  pageId: string | null;
  line: TextLine | null;
  onSave: (lineId: string, text: string, status: LineStatus) => Promise<void>;
  onNextFlagged: () => void;
}

export function LineStripEditor({ pageId, line, onSave, onNextFlagged }: LineStripEditorProps) {
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setDraft(line?.text ?? "");
  }, [line?.id, line?.text]);

  if (!pageId || !line) {
    return (
      <div className="strip-pane empty">
        <p>Выберите строку на скане или в списке, чтобы открыть вырезку и редактор.</p>
        <button type="button" onClick={onNextFlagged} className="btn-primary">
          К следующей спорной (F8)
        </button>
      </div>
    );
  }

  async function commit(nextStatus: LineStatus) {
    if (!line) return;
    setSaving(true);
    try {
      await onSave(line.id, draft, nextStatus);
    } finally {
      setSaving(false);
    }
  }

  const optical = line.hypotheses.find((h) => h.source === "optical");
  const vlm = line.hypotheses.find((h) => h.source === "vlm");

  return (
    <div className="strip-pane">
      <div className="strip-header">
        <div>
          <strong>{line.id}</strong>{" "}
          <span className={`badge status-${line.status}`}>{line.status}</span>
          {line.conf !== null && <span className="conf-pill">conf: {(line.conf * 100).toFixed(1)}%</span>}
        </div>
        <button type="button" onClick={onNextFlagged} className="btn-secondary">
          Следующая спорная (F8)
        </button>
      </div>

      <div className="strip-image-box">
        <img src={lineCropUrl(pageId, line.id)} alt={line.id} />
      </div>

      <textarea
        className="line-input"
        rows={2}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="Текст строки в Unicode..."
      />

      {(optical || vlm) && (
        <div className="hypotheses">
          {optical && (
            <button type="button" className="hyp-pill" onClick={() => setDraft(optical.text)} title="Alt+1">
              <span>Оптика:</span> {optical.text}
            </button>
          )}
          {vlm && (
            <button type="button" className="hyp-pill" onClick={() => setDraft(vlm.text)} title="Alt+2">
              <span>VLM:</span> {vlm.text}
            </button>
          )}
        </div>
      )}

      <div className="strip-actions">
        <button type="button" disabled={saving} onClick={() => void commit(line.status)} className="btn-secondary">
          Сохранить
        </button>
        <button type="button" disabled={saving} onClick={() => void commit("verified")} className="btn-primary">
          Подтвердить (Verified)
        </button>
      </div>
    </div>
  );
}
