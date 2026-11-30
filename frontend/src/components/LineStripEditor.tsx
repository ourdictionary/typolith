import { useCallback, useEffect, useRef, useState } from "react";
import { lineCropUrl } from "../platform";
import type { LineStatus, TextLine } from "../types";
import { CodeMirrorLineEditor, type CodeMirrorLineEditorHandle } from "./CodeMirrorLineEditor";
import { GraphemePalette } from "./GraphemePalette";

interface LineStripEditorProps {
  pageId: string | null;
  line: TextLine | null;
  onSave: (lineId: string, text: string, status: LineStatus) => Promise<void>;
  onNextFlagged: () => void;
}

export function LineStripEditor({
  pageId,
  line,
  onSave,
  onNextFlagged,
}: LineStripEditorProps) {
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const editorRef = useRef<CodeMirrorLineEditorHandle | null>(null);

  useEffect(() => {
    setDraft(line?.text ?? "");
  }, [line?.id, line?.text]);

  const commit = useCallback(
    async (nextStatus: LineStatus, advanceFlagged = false) => {
      if (!line) return;
      setSaving(true);
      try {
        await onSave(line.id, draft, nextStatus);
        if (advanceFlagged) {
          onNextFlagged();
        }
      } finally {
        setSaving(false);
      }
    },
    [line, draft, onSave, onNextFlagged]
  );

  if (!pageId || !line) {
    return (
      <div className="strip-pane empty">
        <p>Выберите строку на скане или в списке, чтобы открыть вырезку и редактор CodeMirror 6.</p>
        <button type="button" onClick={onNextFlagged} className="btn-primary">
          К следующей спорной (F8)
        </button>
      </div>
    );
  }

  const optical = line.hypotheses.find((h) => h.source === "optical");
  const vlm = line.hypotheses.find((h) => h.source === "vlm");

  return (
    <div className="strip-pane">
      <div className="strip-header">
        <div className="strip-meta">
          <strong>{line.id}</strong>{" "}
          <span className={`badge status-${line.status}`}>{line.status}</span>
          {line.conf !== null && (
            <span className="conf-pill">conf: {(line.conf * 100).toFixed(1)}%</span>
          )}
          {line.styles.length > 0 && (
            <span className="rubric-pill">киноварь: {line.styles.length}</span>
          )}
        </div>
        <button type="button" onClick={onNextFlagged} className="btn-secondary">
          Следующая спорная (F8)
        </button>
      </div>

      <div className="strip-image-box">
        <img src={lineCropUrl(pageId, line.id)} alt={line.id} />
      </div>

      <CodeMirrorLineEditor
        ref={editorRef}
        value={draft}
        onChange={setDraft}
        onSave={() => void commit(line.status, false)}
        onConfirmAndNext={() => void commit("verified", true)}
        onPickOptical={() => {
          if (optical) setDraft(optical.text);
        }}
        onPickVlm={() => {
          if (vlm) setDraft(vlm.text);
        }}
        onNextFlagged={onNextFlagged}
      />

      <GraphemePalette onInsert={(snippet) => editorRef.current?.insertText(snippet)} />

      {(optical || vlm) && (
        <div className="hypotheses">
          {line.status === "disagree" && (
            <span className="disagree-badge">Расхождение оптики и VLM — выберите вариант:</span>
          )}
          {optical && (
            <button
              type="button"
              className="hyp-pill"
              onClick={() => setDraft(optical.text)}
              title="Alt+1"
            >
              <span>Оптика (Alt+1):</span> {optical.text}
            </button>
          )}
          {vlm && (
            <button
              type="button"
              className="hyp-pill hyp-pill-vlm"
              onClick={() => setDraft(vlm.text)}
              title="Alt+2"
            >
              <span>VLM (Alt+2):</span> {vlm.text}
            </button>
          )}
        </div>
      )}

      <div className="strip-actions">
        <span className="hotkey-hint">Ctrl+S сохранить · Ctrl+Enter подтвердить и далее</span>
        <button
          type="button"
          disabled={saving}
          onClick={() => void commit(line.status, false)}
          className="btn-secondary"
        >
          Сохранить
        </button>
        <button
          type="button"
          disabled={saving}
          onClick={() => void commit("verified", true)}
          className="btn-primary"
        >
          Подтвердить (Verified)
        </button>
      </div>
    </div>
  );
}
