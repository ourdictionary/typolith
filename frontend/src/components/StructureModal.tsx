import { AlertTriangle, BookA, CheckCircle2, Sparkles, WrapText } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  DehyphenatedPageResponse,
  DetectStylesResponse,
  DictionaryAlphabetProfile,
  DictionaryAuditResponse,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { ModalFrame } from "./Modals";

type StructureTab = "alphabet" | "dehyphen" | "styles";

interface StructureModalProps {
  t: Messages;
  activePageId: string | null;
  onJumpLine: (pageId: string, lineId: string) => void;
  onRefreshPage: () => Promise<void>;
  onClose: () => void;
}

export function StructureModal({
  t,
  activePageId,
  onJumpLine,
  onRefreshPage,
  onClose,
}: StructureModalProps) {
  const [tab, setTab] = useState<StructureTab>("alphabet");
  const [alphabet, setAlphabet] = useState<DictionaryAlphabetProfile>("auto");
  const [showAllHeadwords, setShowAllHeadwords] = useState(false);
  const [auditData, setAuditData] = useState<DictionaryAuditResponse | null>(null);
  const [dehyphData, setDehypData] = useState<DehyphenatedPageResponse | null>(null);
  const [analyzeVisual, setAnalyzeVisual] = useState(true);
  const [styleData, setStyleData] = useState<DetectStylesResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const alphabetOptions = useMemo<Array<SelectOption<DictionaryAlphabetProfile>>>(
    () => [
      { value: "auto", label: t.structAlphaAuto },
      { value: "pre-1918", label: t.structAlphaPre1918 },
      { value: "cu-synodal", label: t.structAlphaCu },
      { value: "sreznevsky", label: t.structAlphaSreznevsky },
      { value: "belarusian-hist", label: t.structAlphaBel },
      { value: "modern-ru", label: t.structAlphaModern },
    ],
    [t]
  );

  const loadAudit = useCallback(async (profile: DictionaryAlphabetProfile) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/project/dictionary-audit?alphabet=${encodeURIComponent(profile)}&limit=300`)
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setAuditData((await res.json()) as DictionaryAuditResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const loadDehyphen = useCallback(async (pageId: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pageId)}/dehyphenated`)
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setDehypData((await res.json()) as DehyphenatedPageResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const runDetectStyles = useCallback(
    async (pageId: string, applyChanges: boolean) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          apiUrl(`/api/pages/${encodeURIComponent(pageId)}/detect-styles`),
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              analyze_visual: analyzeVisual,
              apply: applyChanges,
            }),
          }
        );
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const payload = (await res.json()) as DetectStylesResponse;
        setStyleData(payload);
        if (applyChanges && payload.applied > 0) {
          await onRefreshPage();
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [analyzeVisual, onRefreshPage]
  );

  useEffect(() => {
    if (tab === "alphabet") {
      void loadAudit(alphabet);
    } else if (tab === "dehyphen" && activePageId) {
      void loadDehyphen(activePageId);
    }
  }, [tab, alphabet, activePageId, loadAudit, loadDehyphen]);

  return (
    <ModalFrame title={t.structureTitle} subtitle={t.structureSub} onClose={onClose} wide>
      <div className="struct-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "alphabet"}
          className={tab === "alphabet" ? "filter-pill active" : "filter-pill"}
          onClick={() => setTab("alphabet")}
        >
          <BookA size={14} />
          <span>{t.structTabAlphabet}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "dehyphen"}
          className={tab === "dehyphen" ? "filter-pill active" : "filter-pill"}
          onClick={() => setTab("dehyphen")}
        >
          <WrapText size={14} />
          <span>{t.structTabDehyphen}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "styles"}
          className={tab === "styles" ? "filter-pill active" : "filter-pill"}
          onClick={() => setTab("styles")}
        >
          <Sparkles size={14} />
          <span>{t.structTabStyles}</span>
        </button>
      </div>

      {error && <div className="clusters-error-banner">{error}</div>}

      {tab === "alphabet" && (
        <div className="struct-panel">
          <div className="struct-toolbar">
            <label className="struct-select-wrap">
              <span>{t.structAlphaLabel}</span>
              <CustomSelect
                size="sm"
                value={alphabet}
                options={alphabetOptions}
                onChange={setAlphabet}
                ariaLabel={t.structAlphaLabel}
              />
            </label>
            <label className="checkbox-field">
              <input
                type="checkbox"
                checked={showAllHeadwords}
                onChange={(e) => setShowAllHeadwords(e.target.checked)}
              />
              <span>{t.structShowAllHeadwords}</span>
            </label>
          </div>

          {auditData && (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi">
                  <strong>{auditData.total_headwords}</strong> {t.structHeadwordsLabel}
                </span>
                <span className={auditData.anomaly_count > 0 ? "struct-kpi warn" : "struct-kpi ok"}>
                  <strong>{auditData.anomaly_count}</strong> {t.structAnomaliesLabel}
                </span>
                {auditData.column_swap_suspects > 0 && (
                  <span className="struct-kpi warn">
                    <strong>{auditData.column_swap_suspects}</strong> {t.structColSwapsLabel}
                  </span>
                )}
              </div>

              <div className="struct-list">
                {auditData.anomaly_count === 0 && !showAllHeadwords ? (
                  <div className="struct-ok-box">
                    <CheckCircle2 size={18} />
                    <span>
                      {auditData.total_headwords > 0 ? t.structOrderOk : t.structNoHeadwords}
                    </span>
                  </div>
                ) : showAllHeadwords ? (
                  auditData.entries.map((entry) => (
                    <div
                      key={`${entry.page_id}-${entry.line_id}`}
                      className={entry.out_of_order ? "struct-row warn" : "struct-row"}
                    >
                      <div className="struct-row-main">
                        <strong className="archival-text">{entry.headword}</strong>
                        <span className="muted mono-num">
                          {entry.page_id} · {entry.method}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="mini-link-btn"
                        onClick={() => {
                          onJumpLine(entry.page_id, entry.line_id);
                          onClose();
                        }}
                      >
                        {t.accuracyJumpBtn}
                      </button>
                    </div>
                  ))
                ) : (
                  auditData.anomalies.map((an, i) => (
                    <div key={`${an.page_id}-${an.line_id}-${i}`} className="struct-row warn">
                      <div className="struct-row-main">
                        <div className="struct-row-title">
                          <AlertTriangle size={14} />
                          <strong className="archival-text">{an.headword}</strong>
                          <span className="cluster-reason-tag">
                            {an.kind === "column_order_swap"
                              ? t.structAnomalySwap
                              : an.kind === "duplicate_headword"
                                ? t.structAnomalyDup
                                : t.structAnomalyOrder}
                          </span>
                        </div>
                        <div className="muted archival-text">
                          {an.prev_headword ?? "∅"} → <strong>{an.headword}</strong> →{" "}
                          {an.next_headword ?? "∅"} ({an.page_id})
                        </div>
                      </div>
                      <button
                        type="button"
                        className="mini-link-btn"
                        onClick={() => {
                          onJumpLine(an.page_id, an.line_id);
                          onClose();
                        }}
                      >
                        {t.accuracyJumpBtn}
                      </button>
                    </div>
                  ))
                )}
              </div>
            </>
          )}
        </div>
      )}

      {tab === "dehyphen" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : dehyphData ? (
            <>
              <div className="struct-kpis">
                <span className="struct-kpi">
                  <strong>{dehyphData.total_joins}</strong> {t.structJoinsCount}
                </span>
                <span className="muted">{t.structOriginalPreservedNote}</span>
              </div>
              {dehyphData.joins.length > 0 && (
                <div className="struct-joins-list">
                  {dehyphData.joins.map((j, idx) => (
                    <div key={`${j.left_line_id}-${idx}`} className="struct-row">
                      <div className="struct-row-main archival-text">
                        {j.left_part}- + {j.right_part} → <strong>{j.merged_word}</strong>
                        {j.kept_hyphen && (
                          <span className="cluster-reason-tag">{t.structKeptHyphen}</span>
                        )}
                      </div>
                      <button
                        type="button"
                        className="mini-link-btn"
                        onClick={() => {
                          onJumpLine(dehyphData.page_id, j.left_line_id);
                          onClose();
                        }}
                      >
                        {t.accuracyJumpBtn}
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <div className="struct-preview-box archival-text">
                {dehyphData.regions.length === 0 ? (
                  <p className="muted">{t.readingEmpty}</p>
                ) : (
                  dehyphData.regions.map((r) => <p key={r.region_id}>{r.text}</p>)
                )}
              </div>
            </>
          ) : null}
        </div>
      )}

      {tab === "styles" && (
        <div className="struct-panel">
          {!activePageId ? (
            <p className="muted">{t.accuracyNeedPageHint}</p>
          ) : (
            <>
              <div className="struct-toolbar">
                <label className="checkbox-field">
                  <input
                    type="checkbox"
                    checked={analyzeVisual}
                    onChange={(e) => setAnalyzeVisual(e.target.checked)}
                  />
                  <span>{t.structVisualCheckbox}</span>
                </label>
                <div className="struct-actions">
                  <button
                    type="button"
                    className="tb-btn"
                    disabled={loading}
                    onClick={() => void runDetectStyles(activePageId, false)}
                  >
                    {t.structAnalyzePageBtn}
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={loading || !styleData || styleData.total_suggestions === 0}
                    onClick={() => void runDetectStyles(activePageId, true)}
                  >
                    {t.structApplyStylesBtn}
                  </button>
                </div>
              </div>

              {styleData && (
                <>
                  <div className="struct-kpis">
                    <span className="struct-kpi">
                      <strong>{styleData.total_suggestions}</strong> {t.structFoundSpans}
                    </span>
                    {Object.entries(styleData.by_kind).map(([kind, cnt]) => (
                      <span key={kind} className="cluster-reason-tag">
                        {kind}: {cnt}
                      </span>
                    ))}
                    {styleData.applied > 0 && (
                      <span className="struct-kpi ok">
                        {t.structAppliedSpans}: {styleData.applied}
                      </span>
                    )}
                  </div>
                  <div className="struct-list">
                    {styleData.suggestions.length === 0 ? (
                      <div className="struct-ok-box">{t.structNoStyleSuggestions}</div>
                    ) : (
                      styleData.suggestions.map((s, idx) => (
                        <div key={`${s.line_id}-${s.kind}-${idx}`} className="struct-row">
                          <div className="struct-row-main">
                            <span className="cluster-reason-tag">{s.kind}</span>{" "}
                            <span className="archival-text">{s.snippet}</span>{" "}
                            <span className="muted mono-num">({s.method})</span>
                          </div>
                          <button
                            type="button"
                            className="mini-link-btn"
                            onClick={() => {
                              onJumpLine(styleData.page_id, s.line_id);
                              onClose();
                            }}
                          >
                            {t.accuracyJumpBtn}
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </div>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
      </div>
    </ModalFrame>
  );
}
