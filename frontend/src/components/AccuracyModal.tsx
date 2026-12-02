import {
  CheckCircle2,
  FolderUp,
  GitCompareArrows,
  Loader2,
  Play,
  Target,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  CerConfusionItem,
  CerDiffSegment,
  EnginesInfo,
  EvalCompareModelsResponse,
  EvalReferenceFormat,
  EvalReferenceResponse,
  EvalVerifiedResponse,
  LangCode,
  PowerMode,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { ModalFrame } from "./Modals";

interface AccuracyModalProps {
  t: Messages;
  lang: LangCode;
  engines: EnginesInfo | null;
  activePageId: string | null;
  selectedModel: string;
  powerMode: PowerMode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onOpenModelCatalog: () => void;
  onClose: () => void;
}

type AccuracyTab = "verified" | "reference" | "ab";

function formatConfusionToken(ch: string): string {
  if (!ch) return "∅";
  if (ch === " ") return "␠";
  const first = Array.from(ch)[0] ?? "";
  const isMark = first.normalize("NFD") !== first || /\p{Mn}/u.test(first);
  if (isMark && /\p{Mn}/u.test(first)) {
    return `◌${ch}`;
  }
  return ch;
}

function renderDiffSegments(
  segments: CerDiffSegment[],
  tone: "ref" | "hyp" | "a" | "b"
): React.ReactNode {
  if (!segments || segments.length === 0) {
    return <span className="muted">—</span>;
  }
  return segments.map((seg, idx) =>
    seg.changed ? (
      <mark key={idx} className={`accuracy-diff-mark tone-${tone}`}>
        {seg.text}
      </mark>
    ) : (
      <span key={idx}>{seg.text}</span>
    )
  );
}

function ConfusionsBar({
  items,
  t,
}: {
  items: CerConfusionItem[];
  t: Messages;
}) {
  if (!items || items.length === 0) return null;
  return (
    <div className="accuracy-confusions-box">
      <div className="accuracy-section-title">{t.accuracyConfusionsTitle}</div>
      <div className="accuracy-confusions-row">
        {items.map((item, idx) => (
          <span
            key={`${item.ref}-${item.hyp}-${idx}`}
            className={
              item.diacritic_only
                ? "accuracy-confusion-chip is-diacritic"
                : "accuracy-confusion-chip"
            }
          >
            <span className="archival-text">{formatConfusionToken(item.ref)}</span>
            <span className="muted">→</span>
            <span className="archival-text">{formatConfusionToken(item.hyp)}</span>
            <small className="mono-num">×{item.count}</small>
            {item.diacritic_only && (
              <em className="accuracy-diacr-tag">{t.accuracyDiacriticBadge}</em>
            )}
          </span>
        ))}
      </div>
    </div>
  );
}

export function AccuracyModal({
  t,
  lang,
  engines,
  activePageId,
  selectedModel,
  powerMode,
  onJumpLine,
  onOpenModelCatalog,
  onClose,
}: AccuracyModalProps) {
  const [tab, setTab] = useState<AccuracyTab>("verified");

  const localModels = useMemo(() => engines?.local_models ?? [], [engines?.local_models]);

  const modelOptions = useMemo<Array<SelectOption<string>>>(() => {
    const entries = engines?.registry.models ?? [];
    return localModels.map((m) => {
      const fname = m.split("/").pop() ?? m;
      const match = entries.find((e) => e.installed_path === m);
      if (match) {
        const title = lang === "ru" ? match.title_ru || match.title : match.title;
        return { value: m, label: title, description: fname };
      }
      return { value: m, label: fname };
    });
  }, [localModels, engines?.registry.models, lang]);

  /* -------- Tab 1: Verified lines auto-CER -------- */
  const [verifiedScope, setVerifiedScope] = useState<"page" | "project">("project");
  const [verifiedModel, setVerifiedModel] = useState<string>("");
  const [verifiedLoading, setVerifiedLoading] = useState(false);
  const [verifiedErr, setVerifiedErr] = useState<string | null>(null);
  const [verifiedReport, setVerifiedReport] = useState<EvalVerifiedResponse | null>(null);

  const verifiedScopeOptions = useMemo<Array<SelectOption<"project" | "page">>>(
    () => [
      { value: "project", label: t.accuracyScopeProject },
      {
        value: "page",
        label: activePageId ? `${t.accuracyScopePage} (${activePageId})` : t.accuracyScopePage,
        disabled: !activePageId,
      },
    ],
    [t.accuracyScopeProject, t.accuracyScopePage, activePageId]
  );

  const verifiedModelOptions = useMemo<Array<SelectOption<string>>>(
    () => [{ value: "", label: t.accuracyBaselineOnlyOption }, ...modelOptions],
    [t.accuracyBaselineOnlyOption, modelOptions]
  );

  const runVerifiedEval = useCallback(
    async (scopeVal: "page" | "project", modelVal: string) => {
      if (scopeVal === "page" && !activePageId) return;
      setVerifiedLoading(true);
      setVerifiedErr(null);
      try {
        const res = await fetch(apiUrl("/api/eval/verified"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scope: scopeVal,
            page_id: activePageId,
            compare_model_path: modelVal || null,
            power_mode: powerMode,
          }),
        });
        const body = (await res.json()) as EvalVerifiedResponse & { detail?: string };
        if (!res.ok) {
          throw new Error(body.detail || `Error (${res.status})`);
        }
        setVerifiedReport(body);
      } catch (err) {
        setVerifiedErr(err instanceof Error ? err.message : String(err));
      } finally {
        setVerifiedLoading(false);
      }
    },
    [activePageId, powerMode]
  );

  useEffect(() => {
    void runVerifiedEval(verifiedScope, "");
  }, [verifiedScope, runVerifiedEval]);

  /* -------- Tab 2: External Reference -------- */
  const [refText, setRefText] = useState("");
  const [refFormat, setRefFormat] = useState<EvalReferenceFormat>("auto");
  const [refModel, setRefModel] = useState<string>("");
  const [refDehyphenate, setRefDehyphenate] = useState(true);
  const [refFileName, setRefFileName] = useState<string | null>(null);
  const [refLoading, setRefLoading] = useState(false);
  const [refErr, setRefErr] = useState<string | null>(null);
  const [refReport, setRefReport] = useState<EvalReferenceResponse | null>(null);

  const refFormatOptions = useMemo<Array<SelectOption<EvalReferenceFormat>>>(
    () => [
      { value: "auto", label: t.accuracyRefFormatAuto },
      { value: "continuous", label: t.accuracyRefFormatContinuous },
      { value: "lines", label: t.accuracyRefFormatLines },
      { value: "tsv", label: t.accuracyRefFormatTsv },
      { value: "pagexml", label: t.accuracyRefFormatXml },
    ],
    [t]
  );

  const refSourceOptions = useMemo<Array<SelectOption<string>>>(
    () => [{ value: "", label: t.accuracyRefCurrentTextOption }, ...modelOptions],
    [t.accuracyRefCurrentTextOption, modelOptions]
  );

  async function runReferenceEval() {
    if (!activePageId || !refText.trim()) return;
    setRefLoading(true);
    setRefErr(null);
    try {
      const res = await fetch(apiUrl("/api/eval/reference"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          page_id: activePageId,
          reference_text: refText,
          reference_format: refFormat,
          model_path: refModel || null,
          dehyphenate: refDehyphenate,
          power_mode: powerMode,
        }),
      });
      const body = (await res.json()) as EvalReferenceResponse & { detail?: string };
      if (!res.ok) {
        throw new Error(body.detail || `Error (${res.status})`);
      }
      setRefReport(body);
    } catch (err) {
      setRefErr(err instanceof Error ? err.message : String(err));
    } finally {
      setRefLoading(false);
    }
  }

  /* -------- Tab 3: Reference-Free Model A vs B -------- */
  const defaultModelA = selectedModel && localModels.includes(selectedModel)
    ? selectedModel
    : (localModels[0] ?? "");
  const defaultModelB = localModels.find((m) => m !== defaultModelA) ?? (localModels[1] ?? "");

  const [abModelA, setAbModelA] = useState<string>(defaultModelA);
  const [abModelB, setAbModelB] = useState<string>(defaultModelB);
  const [abOnlyDiff, setAbOnlyDiff] = useState(true);
  const [abLoading, setAbLoading] = useState(false);
  const [abErr, setAbErr] = useState<string | null>(null);
  const [abReport, setAbReport] = useState<EvalCompareModelsResponse | null>(null);

  useEffect(() => {
    if (!abModelA && defaultModelA) setAbModelA(defaultModelA);
    if (!abModelB && defaultModelB) setAbModelB(defaultModelB);
  }, [abModelA, abModelB, defaultModelA, defaultModelB]);

  async function runAbEval() {
    if (!activePageId || !abModelA || !abModelB) return;
    setAbLoading(true);
    setAbErr(null);
    try {
      const res = await fetch(apiUrl("/api/eval/compare-models"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          page_id: activePageId,
          model_a_path: abModelA,
          model_b_path: abModelB,
          only_disagreements: abOnlyDiff,
          power_mode: powerMode,
        }),
      });
      const body = (await res.json()) as EvalCompareModelsResponse & { detail?: string };
      if (!res.ok) {
        throw new Error(body.detail || `Error (${res.status})`);
      }
      setAbReport(body);
    } catch (err) {
      setAbErr(err instanceof Error ? err.message : String(err));
    } finally {
      setAbLoading(false);
    }
  }

  const activeVerifiedSummary = verifiedReport?.candidate ?? verifiedReport?.baseline ?? null;
  const verifiedErrorLines = useMemo(
    () =>
      (activeVerifiedSummary?.line_results ?? []).filter((ln) => !ln.exact),
    [activeVerifiedSummary]
  );

  function formatDeltaPp(val: number, higherIsBetter = false): { text: string; cls: string } {
    const sign = val > 0 ? "+" : "";
    const text = `${sign}${val.toFixed(2)}`;
    if (Math.abs(val) < 1e-6) return { text: "0.00", cls: "is-neutral" };
    const good = higherIsBetter ? val > 0 : val < 0;
    return { text, cls: good ? "is-good" : "is-bad" };
  }

  return (
    <ModalFrame
      title={t.accuracyModalTitle}
      subtitle={t.accuracyModalSub}
      onClose={onClose}
      wide
    >
      <div className="segmented-control accuracy-tabs" role="tablist" aria-label={t.accuracyModalTitle}>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "verified"}
          className={tab === "verified" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("verified")}
        >
          {t.accuracyTabVerified}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "reference"}
          className={tab === "reference" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("reference")}
        >
          {t.accuracyTabReference}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "ab"}
          className={tab === "ab" ? "seg-btn active" : "seg-btn"}
          onClick={() => setTab("ab")}
        >
          {t.accuracyTabAb}
        </button>
      </div>

      {/* ================= TAB 1: AUTO-CER FROM VERIFIED EDITS ================= */}
      {tab === "verified" && (
        <div className="accuracy-tab-panel">
          <div className="accuracy-controls-grid">
            <div className="field">
              <span>{t.accuracyScopeLabel}</span>
              <CustomSelect
                size="md"
                value={verifiedScope}
                options={verifiedScopeOptions}
                onChange={setVerifiedScope}
                ariaLabel={t.accuracyScopeLabel}
              />
            </div>

            <div className="field">
              <span>{t.accuracyTestModelLabel}</span>
              <div className="inline-input-row">
                <div className="accuracy-select-flex">
                  <CustomSelect
                    size="md"
                    value={verifiedModel}
                    options={verifiedModelOptions}
                    onChange={setVerifiedModel}
                    ariaLabel={t.accuracyTestModelLabel}
                  />
                </div>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={verifiedLoading || (verifiedScope === "page" && !activePageId)}
                  onClick={() => void runVerifiedEval(verifiedScope, verifiedModel)}
                >
                  {verifiedLoading ? (
                    <Loader2 size={15} className="spin" />
                  ) : (
                    <Play size={15} />
                  )}
                  <span>{t.accuracyRunVerifiedBtn}</span>
                </button>
              </div>
            </div>
          </div>

          {verifiedErr && <div className="warn-box">{verifiedErr}</div>}

          {verifiedReport && verifiedReport.verified_total === 0 && (
            <div className="accuracy-empty-box">{t.accuracyNoVerified}</div>
          )}

          {verifiedReport &&
            verifiedReport.verified_total > 0 &&
            !verifiedReport.candidate &&
            verifiedReport.baseline.lines_evaluated === 0 && (
              <div className="accuracy-empty-box">{t.accuracyNoOpticalHint}</div>
            )}

          {verifiedReport && activeVerifiedSummary && activeVerifiedSummary.lines_evaluated > 0 && (
            <>
              <div className="accuracy-metrics-grid">
                <div className="metric-box">
                  <span className="metric-label">{t.accuracyMetricCerFull}</span>
                  <div className="accuracy-metric-val-row">
                    <strong className="mono-num">
                      {activeVerifiedSummary.cer_full_pct.toFixed(2)}%
                    </strong>
                    {verifiedReport.delta && (() => {
                      const d = formatDeltaPp(verifiedReport.delta.cer_full_delta_pp, false);
                      return <span className={`accuracy-delta mono-num ${d.cls}`}>{d.text}</span>;
                    })()}
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">{t.accuracyMetricCerLetters}</span>
                  <div className="accuracy-metric-val-row">
                    <strong className="mono-num">
                      {activeVerifiedSummary.cer_letters_pct.toFixed(2)}%
                    </strong>
                    {verifiedReport.delta && (() => {
                      const d = formatDeltaPp(verifiedReport.delta.cer_letters_delta_pp, false);
                      return <span className={`accuracy-delta mono-num ${d.cls}`}>{d.text}</span>;
                    })()}
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">{t.accuracyMetricExact}</span>
                  <div className="accuracy-metric-val-row">
                    <strong className="mono-num">
                      {activeVerifiedSummary.exact_pct.toFixed(1)}%
                    </strong>
                    {verifiedReport.delta && (() => {
                      const d = formatDeltaPp(verifiedReport.delta.exact_delta_pp, true);
                      return <span className={`accuracy-delta mono-num ${d.cls}`}>{d.text}</span>;
                    })()}
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">{t.accuracyMetricLines}</span>
                  <strong className="mono-num">
                    {activeVerifiedSummary.lines_evaluated}
                    {activeVerifiedSummary.elapsed_ms != null
                      ? ` · ${Math.round(activeVerifiedSummary.elapsed_ms)} ms`
                      : ""}
                  </strong>
                </div>
              </div>

              {verifiedReport.delta && (
                <div className="accuracy-delta-bar mono-num">
                  <span className="accuracy-delta-pill is-good">
                    +{verifiedReport.delta.improved_lines} {t.accuracyDeltaImproved}
                  </span>
                  <span className="accuracy-delta-pill is-bad">
                    −{verifiedReport.delta.worsened_lines} {t.accuracyDeltaWorsened}
                  </span>
                  <span className="accuracy-delta-pill is-neutral">
                    {verifiedReport.delta.unchanged_lines} {t.accuracyDeltaUnchanged}
                  </span>
                </div>
              )}

              <ConfusionsBar items={activeVerifiedSummary.top_confusions} t={t} />

              {verifiedErrorLines.length === 0 ? (
                <div className="coverage-ok-note">
                  <CheckCircle2 size={15} />
                  <span>{t.accuracyExactMatchBanner}</span>
                </div>
              ) : (
                <div className="accuracy-diff-list">
                  {verifiedErrorLines.map((item) => (
                    <div key={`${item.page_id}-${item.line_id}`} className="accuracy-diff-card">
                      <div className="accuracy-diff-head">
                        <span className="mono-num muted">
                          {item.page_id} · {item.line_id}
                        </span>
                        <span className="accuracy-cer-badge mono-num">
                          CER {item.cer_full_pct.toFixed(1)}%
                        </span>
                        <button
                          type="button"
                          className="tb-btn accuracy-jump-btn"
                          onClick={() => onJumpLine(item.page_id, item.line_id)}
                        >
                          {t.accuracyJumpBtn}
                        </button>
                      </div>
                      <div className="accuracy-diff-line">
                        <span className="accuracy-side-tag">{t.accuracyRefLabel}</span>
                        <div className="archival-text">{renderDiffSegments(item.ref_diff, "ref")}</div>
                      </div>
                      <div className="accuracy-diff-line">
                        <span className="accuracy-side-tag">{t.accuracyHypLabel}</span>
                        <div className="archival-text">{renderDiffSegments(item.hyp_diff, "hyp")}</div>
                      </div>
                    </div>
                  ))}
                  {activeVerifiedSummary.truncated_lines > 0 && (
                    <div className="muted mono-num">
                      {t.accuracyTruncatedNote} {activeVerifiedSummary.truncated_lines}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* ================= TAB 2: EXTERNAL REFERENCE COMPARISON ================= */}
      {tab === "reference" && (
        <div className="accuracy-tab-panel">
          {!activePageId ? (
            <div className="accuracy-empty-box">{t.accuracyNeedPageHint}</div>
          ) : (
            <>
              <div className="accuracy-ref-upload-row">
                <label className="tb-btn file-picker-label">
                  <FolderUp size={15} />
                  <span>{t.accuracyRefFileBtn}</span>
                  <input
                    type="file"
                    accept=".txt,.tsv,.xml"
                    hidden
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const txt = await f.text();
                      setRefText(txt);
                      setRefFileName(f.name);
                      e.target.value = "";
                    }}
                  />
                </label>
                {refFileName && <span className="file-chip mono-num">{refFileName}</span>}
                <span className="muted mono-num">
                  {t.accuracyScopePage}: {activePageId}
                </span>
              </div>

              <textarea
                className="accuracy-ref-textarea archival-text"
                rows={5}
                value={refText}
                onChange={(e) => setRefText(e.target.value)}
                placeholder={t.accuracyRefPlaceholder}
              />

              <div className="accuracy-controls-grid">
                <div className="field">
                  <span>{t.accuracyRefFormatLabel}</span>
                  <CustomSelect
                    size="md"
                    value={refFormat}
                    options={refFormatOptions}
                    onChange={setRefFormat}
                    ariaLabel={t.accuracyRefFormatLabel}
                  />
                </div>

                <div className="field">
                  <span>{t.accuracyRefSourceLabel}</span>
                  <CustomSelect
                    size="md"
                    value={refModel}
                    options={refSourceOptions}
                    onChange={setRefModel}
                    ariaLabel={t.accuracyRefSourceLabel}
                  />
                </div>
              </div>

              <div className="accuracy-action-bar">
                {(refFormat === "auto" || refFormat === "continuous") ? (
                  <label className="checkbox-field">
                    <input
                      type="checkbox"
                      checked={refDehyphenate}
                      onChange={(e) => setRefDehyphenate(e.target.checked)}
                    />
                    <span>{t.accuracyRefDehyphenate}</span>
                  </label>
                ) : (
                  <span />
                )}

                <button
                  type="button"
                  className="btn-primary"
                  disabled={refLoading || !refText.trim()}
                  onClick={() => void runReferenceEval()}
                >
                  {refLoading ? <Loader2 size={15} className="spin" /> : <Target size={15} />}
                  <span>{t.accuracyRefRunBtn}</span>
                </button>
              </div>

              {refErr && <div className="warn-box">{refErr}</div>}

              {refReport && (
                <>
                  {refReport.warning && <div className="warn-box">{refReport.warning}</div>}
                  <div className="accuracy-metrics-grid">
                    <div className="metric-box">
                      <span className="metric-label">{t.accuracyMetricCerFull}</span>
                      <strong className="mono-num">{refReport.cer_full_pct.toFixed(2)}%</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{t.accuracyMetricCerLetters}</span>
                      <strong className="mono-num">{refReport.cer_letters_pct.toFixed(2)}%</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{t.accuracyMetricExact}</span>
                      <strong className="mono-num">{refReport.exact_pct.toFixed(1)}%</strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{refReport.detected_format.toUpperCase()}</span>
                      <strong className="mono-num">
                        {refReport.lines_evaluated} {t.linesCount}
                        {refReport.elapsed_ms != null
                          ? ` · ${Math.round(refReport.elapsed_ms)} ms`
                          : ""}
                      </strong>
                    </div>
                  </div>

                  <ConfusionsBar items={refReport.top_confusions} t={t} />

                  {refReport.continuous_diff ? (
                    <div className="accuracy-diff-card">
                      <div className="accuracy-diff-head">
                        <strong>{t.accuracyRefContinuousTitle}</strong>
                        <span className="mono-num muted">{refReport.source_label}</span>
                      </div>
                      <div className="accuracy-diff-line">
                        <span className="accuracy-side-tag">{t.accuracyRefLabel}</span>
                        <div className="archival-text accuracy-continuous-block">
                          {renderDiffSegments(refReport.continuous_diff.ref_diff, "ref")}
                        </div>
                      </div>
                      <div className="accuracy-diff-line">
                        <span className="accuracy-side-tag">{t.accuracyHypLabel}</span>
                        <div className="archival-text accuracy-continuous-block">
                          {renderDiffSegments(refReport.continuous_diff.hyp_diff, "hyp")}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="accuracy-diff-list">
                      {refReport.line_results.map((item) => (
                        <div key={`${item.page_id}-${item.line_id}`} className="accuracy-diff-card">
                          <div className="accuracy-diff-head">
                            <span className="mono-num muted">
                              #{item.reading_order + 1} · {item.line_id}
                            </span>
                            <span className="accuracy-cer-badge mono-num">
                              CER {item.cer_full_pct.toFixed(1)}%
                            </span>
                            <button
                              type="button"
                              className="tb-btn accuracy-jump-btn"
                              onClick={() => onJumpLine(item.page_id, item.line_id)}
                            >
                              {t.accuracyJumpBtn}
                            </button>
                          </div>
                          <img
                            className="accuracy-ab-crop"
                            src={apiUrl(item.crop_url)}
                            alt={item.line_id}
                            loading="lazy"
                          />
                          <div className="accuracy-diff-line">
                            <span className="accuracy-side-tag">{t.accuracyRefLabel}</span>
                            <div className="archival-text">{renderDiffSegments(item.ref_diff, "ref")}</div>
                          </div>
                          <div className="accuracy-diff-line">
                            <span className="accuracy-side-tag">{t.accuracyHypLabel}</span>
                            <div className="archival-text">{renderDiffSegments(item.hyp_diff, "hyp")}</div>
                          </div>
                        </div>
                      ))}
                      {refReport.truncated_lines > 0 && (
                        <div className="muted mono-num">
                          {t.accuracyTruncatedNote} {refReport.truncated_lines}
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </div>
      )}

      {/* ================= TAB 3: MODEL A vs B ================= */}
      {tab === "ab" && (
        <div className="accuracy-tab-panel">
          {localModels.length < 2 ? (
            <div className="accuracy-empty-box">
              <strong>{t.accuracyAbNeedTwoTitle}</strong>
              <p className="muted">{t.accuracyAbNeedTwoHint}</p>
              <button type="button" className="btn-primary" onClick={onOpenModelCatalog}>
                {t.openModelCatalogBtn}
              </button>
            </div>
          ) : !activePageId ? (
            <div className="accuracy-empty-box">{t.accuracyNeedPageHint}</div>
          ) : (
            <>
              <div className="accuracy-controls-grid">
                <div className="field">
                  <span>{t.accuracyAbModelALabel}</span>
                  <CustomSelect
                    size="md"
                    value={abModelA}
                    options={modelOptions}
                    onChange={setAbModelA}
                    ariaLabel={t.accuracyAbModelALabel}
                  />
                </div>

                <div className="field">
                  <span>{t.accuracyAbModelBLabel}</span>
                  <CustomSelect
                    size="md"
                    value={abModelB}
                    options={modelOptions}
                    onChange={setAbModelB}
                    ariaLabel={t.accuracyAbModelBLabel}
                  />
                </div>
              </div>

              <div className="accuracy-action-bar">
                <label className="checkbox-field">
                  <input
                    type="checkbox"
                    checked={abOnlyDiff}
                    onChange={(e) => setAbOnlyDiff(e.target.checked)}
                  />
                  <span>{t.accuracyAbOnlyDiff}</span>
                </label>

                <button
                  type="button"
                  className="btn-primary"
                  disabled={abLoading || !abModelA || !abModelB}
                  onClick={() => void runAbEval()}
                >
                  {abLoading ? (
                    <Loader2 size={15} className="spin" />
                  ) : (
                    <GitCompareArrows size={15} />
                  )}
                  <span>{t.accuracyAbRunBtn}</span>
                </button>
              </div>

              {abErr && <div className="warn-box">{abErr}</div>}

              {abReport && (
                <>
                  <div className="accuracy-metrics-grid">
                    <div className="metric-box">
                      <span className="metric-label">{t.accuracyAbAgreement}</span>
                      <strong className="mono-num">
                        {abReport.agreement_pct.toFixed(1)}% ({abReport.identical_lines}/
                        {abReport.total_lines})
                      </strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{t.accuracyAbDisagree}</span>
                      <strong className="mono-num">
                        {abReport.disagree_lines} ({t.accuracyAbDiacriticOnly}:{" "}
                        {abReport.diacritic_only_disagreements})
                      </strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{abReport.model_a_id}</span>
                      <strong className="mono-num">
                        {Math.round(abReport.mean_conf_a * 100)}% ·{" "}
                        {Math.round(abReport.elapsed_ms_a)} ms
                      </strong>
                    </div>
                    <div className="metric-box">
                      <span className="metric-label">{abReport.model_b_id}</span>
                      <strong className="mono-num">
                        {Math.round(abReport.mean_conf_b * 100)}% ·{" "}
                        {Math.round(abReport.elapsed_ms_b)} ms
                      </strong>
                    </div>
                  </div>

                  {abReport.disagree_lines === 0 && abOnlyDiff ? (
                    <div className="coverage-ok-note">
                      <CheckCircle2 size={15} />
                      <span>{t.accuracyAbAllAgree}</span>
                    </div>
                  ) : (
                    <div className="accuracy-diff-list">
                      {abReport.lines.map((item) => (
                        <div key={`${item.page_id}-${item.line_id}`} className="accuracy-diff-card">
                          <div className="accuracy-diff-head">
                            <span className="mono-num muted">
                              #{item.reading_order + 1} · {item.line_id}
                            </span>
                            {item.diacritic_only && (
                              <span className="accuracy-diacr-tag">{t.accuracyDiacriticBadge}</span>
                            )}
                            <button
                              type="button"
                              className="tb-btn accuracy-jump-btn"
                              onClick={() => onJumpLine(item.page_id, item.line_id)}
                            >
                              {t.accuracyJumpBtn}
                            </button>
                          </div>
                          <img
                            className="accuracy-ab-crop"
                            src={apiUrl(item.crop_url)}
                            alt={item.line_id}
                            loading="lazy"
                          />
                          <div className="accuracy-diff-line">
                            <span className="accuracy-side-tag">
                              A ({Math.round(item.conf_a * 100)}%)
                            </span>
                            <div className="archival-text">{renderDiffSegments(item.diff_a, "a")}</div>
                          </div>
                          <div className="accuracy-diff-line">
                            <span className="accuracy-side-tag">
                              B ({Math.round(item.conf_b * 100)}%)
                            </span>
                            <div className="archival-text">{renderDiffSegments(item.diff_b, "b")}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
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
