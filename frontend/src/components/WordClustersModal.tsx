import { Check, CheckSquare, Loader2, Search, Sparkles, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  LangCode,
  WordClusterApplyResponse,
  WordClusterBatchApplyResponse,
  WordClusterFilter,
  WordClusterItem,
  WordClusterOccurrence,
  WordClusterReason,
  WordClustersResponse,
} from "../types";
import { ModalFrame } from "./Modals";

interface WordClustersModalProps {
  t: Messages;
  lang: LangCode;
  onJumpLine: (pageId: string, lineId: string) => void;
  onAfterApply: (res: WordClusterApplyResponse | WordClusterBatchApplyResponse) => Promise<void>;
  onClose: () => void;
}

function occKey(occ: WordClusterOccurrence): string {
  return `${occ.page_id}::${occ.line_id}`;
}

export function WordClustersModal({
  t,
  lang,
  onJumpLine,
  onAfterApply,
  onClose,
}: WordClustersModalProps) {
  const [filterMode, setFilterMode] = useState<WordClusterFilter>("suspect");
  const [query, setQuery] = useState("");
  const [data, setData] = useState<WordClustersResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedWord, setSelectedWord] = useState<string | null>(null);
  const [replacement, setReplacement] = useState("");
  const [includeVerified, setIncludeVerified] = useState(false);
  const [selectedOccKeys, setSelectedOccKeys] = useState<Set<string>>(() => new Set());
  const [lastResult, setLastResult] = useState<
    WordClusterApplyResponse | WordClusterBatchApplyResponse | null
  >(null);

  const loadClusters = useCallback(
    async (mode: WordClusterFilter, search: string, keepWord?: string | null) => {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams({
          filter: mode,
          q: search,
          limit: "120",
          max_occurrences: "60",
        });
        const res = await fetch(apiUrl(`/api/project/word-clusters?${params.toString()}`));
        if (!res.ok) {
          throw await extractApiError(res, lang, "clusters");
        }
        const payload = (await res.json()) as WordClustersResponse;
        setData(payload);

        const preferred =
          (keepWord && payload.clusters.find((c) => c.word === keepWord)) ||
          payload.clusters[0] ||
          null;
        if (preferred) {
          setSelectedWord(preferred.word);
          setReplacement(preferred.suggested_fix ?? preferred.word);
        } else {
          setSelectedWord(null);
          setReplacement("");
        }
      } catch (err) {
        setError(formatUserError(err, lang, "clusters"));
      } finally {
        setLoading(false);
      }
    },
    [lang]
  );

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadClusters(filterMode, query, selectedWord);
    }, 150);
    return () => window.clearTimeout(timer);
  }, [filterMode, query, loadClusters]);

  const activeCluster: WordClusterItem | null = useMemo(() => {
    if (!data || !selectedWord) return null;
    return data.clusters.find((c) => c.word === selectedWord) ?? data.clusters[0] ?? null;
  }, [data, selectedWord]);

  useEffect(() => {
    if (!activeCluster) {
      setSelectedOccKeys(new Set());
      return;
    }
    const next = new Set<string>();
    for (const occ of activeCluster.occurrences) {
      if (occ.status !== "verified" || includeVerified) {
        next.add(occKey(occ));
      }
    }
    setSelectedOccKeys(next);
  }, [activeCluster, includeVerified]);

  const selectCluster = (cluster: WordClusterItem) => {
    setSelectedWord(cluster.word);
    setReplacement(cluster.suggested_fix ?? cluster.word);
    setLastResult(null);
  };

  const reasonLabel = (reason: WordClusterReason): string => {
    switch (reason) {
      case "mixed_script":
        return t.clustersReasonMixed;
      case "broken_diacritic":
        return t.clustersReasonDiacritic;
      case "variant_conflict":
        return t.clustersReasonVariant;
      case "low_conf":
        return t.clustersReasonLowConf;
      case "rare":
        return t.clustersReasonRare;
    }
  };

  const toggleOcc = (occ: WordClusterOccurrence) => {
    if (occ.status === "verified" && !includeVerified) return;
    const key = occKey(occ);
    setSelectedOccKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const selectableOccs = useMemo(() => {
    if (!activeCluster) return [];
    return activeCluster.occurrences.filter(
      (occ) => occ.status !== "verified" || includeVerified
    );
  }, [activeCluster, includeVerified]);

  const toggleAllOccs = () => {
    if (selectedOccKeys.size >= selectableOccs.length) {
      setSelectedOccKeys(new Set());
    } else {
      setSelectedOccKeys(new Set(selectableOccs.map((occ) => occKey(occ))));
    }
  };

  const handleApply = async () => {
    if (!activeCluster || applying) return;
    const targetsMap = new Map<string, { page_id: string; line_id: string }>();
    for (const occ of activeCluster.occurrences) {
      if (selectedOccKeys.has(occKey(occ))) {
        targetsMap.set(occKey(occ), { page_id: occ.page_id, line_id: occ.line_id });
      }
    }
    if (targetsMap.size === 0) return;

    setApplying(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/word-clusters/apply"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          word: activeCluster.word,
          replacement,
          targets: Array.from(targetsMap.values()),
          include_verified: includeVerified,
          mark_verified: false,
        }),
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "clusters");
      }
      const applied = (await res.json()) as WordClusterApplyResponse;
      setLastResult(applied);
      await onAfterApply(applied);
      await loadClusters(filterMode, query, null);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setApplying(false);
    }
  };

  const confidentFixes = useMemo(() => {
    if (!data) return [];
    return data.clusters.filter(
      (c) =>
        Boolean(c.suggested_fix) &&
        c.suggested_fix !== c.word &&
        (c.unverified_count > 0 || includeVerified) &&
        (c.suggestion_confidence ?? 0) >= 0.8
    );
  }, [data, includeVerified]);

  const handleApplyBatch = async () => {
    if (applying || confidentFixes.length === 0) return;
    setApplying(true);
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/project/word-clusters/apply-batch"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fixes: confidentFixes.map((c) => ({
            word: c.word,
            replacement: c.suggested_fix ?? c.word,
          })),
          include_verified: includeVerified,
          mark_verified: false,
        }),
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "clusters");
      }
      const applied = (await res.json()) as WordClusterBatchApplyResponse;
      setLastResult(applied);
      await onAfterApply(applied);
      await loadClusters(filterMode, query, null);
    } catch (err) {
      setError(formatUserError(err, lang, "clusters"));
    } finally {
      setApplying(false);
    }
  };

  const suggestionKindLabel = (kind: WordClusterItem["suggestion_kind"]): string => {
    switch (kind) {
      case "diacritic_ortho":
        return t.clustersKindDiacritic;
      case "ocr_confusion":
        return t.clustersKindOcr;
      case "edit_1":
        return t.clustersKindEdit1;
      case "edit_2":
        return t.clustersKindEdit2;
      default:
        return "";
    }
  };

  const filters: Array<{ id: WordClusterFilter; label: string; count?: number }> = [
    { id: "typos", label: t.clustersFilterTypos, count: data?.typo_words },
    { id: "suspect", label: t.clustersFilterSuspect, count: data?.suspect_words },
    { id: "variants", label: t.clustersFilterVariants, count: data?.variant_words },
    { id: "low_conf", label: t.clustersFilterLowConf, count: data?.low_conf_words },
    { id: "rare", label: t.clustersFilterRare, count: data?.rare_words },
    { id: "all", label: t.clustersFilterAll, count: data?.unique_words },
  ];

  return (
    <ModalFrame
      title={t.clustersTitle}
      subtitle={t.clustersSub}
      onClose={onClose}
      wide
    >
      <div className="clusters-modal">
        <div className="clusters-toolbar">
          <div className="clusters-filters">
            {filters.map((f) => (
              <button
                key={f.id}
                type="button"
                className={filterMode === f.id ? "filter-pill active" : "filter-pill"}
                onClick={() => setFilterMode(f.id)}
              >
                {f.label}
                {f.count !== undefined ? ` (${f.count})` : ""}
              </button>
            ))}
          </div>

          <div className="clusters-search-box">
            <Search size={14} className="muted" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t.clustersSearchPlaceholder}
            />
          </div>
        </div>

        {data && (
          <div className="clusters-stats-bar mono-num">
            <span>
              {t.clustersTotalWords}: {data.unique_words} · {t.clustersTotalTokens}:{" "}
              {data.total_tokens}
            </span>
            <div className="clusters-stats-actions">
              {confidentFixes.length > 0 && (
                <button
                  type="button"
                  className="btn-soft-accent clusters-batch-btn"
                  disabled={applying}
                  onClick={() => void handleApplyBatch()}
                >
                  <Sparkles size={13} />
                  <span>
                    {t.clustersApplyConfident} ({confidentFixes.length})
                  </span>
                </button>
              )}
              <span>
                {t.clustersShown}: {data.returned} / {data.total_matched}
              </span>
            </div>
          </div>
        )}

        {error && <div className="clusters-error-banner">{error}</div>}
        {lastResult && (
          <div className="clusters-success-banner">
            <Check size={15} />
            <span>
              {"fixes_applied" in lastResult ? t.clustersBatchAppliedMsg : t.clustersAppliedMsg}:{" "}
              {lastResult.occurrences_replaced} ({lastResult.lines_changed} {t.linesCount},{" "}
              {lastResult.pages_changed} {t.pagesCount})
            </span>
          </div>
        )}

        <div className="clusters-layout">
          <div className="clusters-list">
            {loading && !data ? (
              <div className="clusters-empty">
                <Loader2 size={18} className="spin" />
              </div>
            ) : !data || data.clusters.length === 0 ? (
              <div className="clusters-empty muted">{t.clustersEmpty}</div>
            ) : (
              data.clusters.map((item) => {
                const isActive = activeCluster?.word === item.word;
                return (
                  <button
                    key={item.word}
                    type="button"
                    className={isActive ? "cluster-item active" : "cluster-item"}
                    onClick={() => selectCluster(item)}
                  >
                    <div className="cluster-item-top">
                      <span className="cluster-word-text">{item.word}</span>
                      <span className="cluster-count-badge mono-num">
                        ×{item.count}
                      </span>
                    </div>
                    <div className="cluster-item-meta">
                      {item.reasons.map((r) => (
                        <span key={r} className={`cluster-reason-tag reason-${r}`}>
                          {reasonLabel(r)}
                        </span>
                      ))}
                      {item.suggested_fix && (
                        <span className="cluster-suggestion-chip">
                          → {item.suggested_fix}
                          {item.suggested_count ? ` (×${item.suggested_count})` : ""}
                        </span>
                      )}
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="clusters-detail">
            {!activeCluster ? (
              <div className="clusters-empty muted">{t.clustersSelectHint}</div>
            ) : (
              <>
                <div className="cluster-fix-bar">
                  <div className="cluster-fix-header">
                    <div>
                      <strong className="cluster-detail-word">{activeCluster.word}</strong>
                      <span className="muted mono-num">
                        {" "}
                        · ×{activeCluster.count} ({t.clustersUnverified}:{" "}
                        {activeCluster.unverified_count})
                      </span>
                    </div>
                    {activeCluster.suggested_fix && (
                      <button
                        type="button"
                        className="btn-soft-accent"
                        onClick={() => setReplacement(activeCluster.suggested_fix ?? "")}
                      >
                        <Sparkles size={14} />
                        <span>
                          {t.clustersUseSuggestion}: {activeCluster.suggested_fix}
                          {activeCluster.suggested_count ? ` (×${activeCluster.suggested_count})` : ""}
                          {activeCluster.suggestion_kind
                            ? ` · ${suggestionKindLabel(activeCluster.suggestion_kind)}`
                            : ""}
                          {activeCluster.suggestion_confidence != null
                            ? ` ${Math.round(activeCluster.suggestion_confidence * 100)}%`
                            : ""}
                        </span>
                      </button>
                    )}
                  </div>

                  <div className="cluster-fix-controls">
                    <label className="cluster-replace-input">
                      <span>{t.replaceWith}</span>
                      <input
                        type="text"
                        value={replacement}
                        onChange={(e) => setReplacement(e.target.value)}
                      />
                    </label>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={applying || selectedOccKeys.size === 0 || replacement === activeCluster.word}
                      onClick={() => void handleApply()}
                    >
                      {applying ? (
                        <Loader2 size={14} className="spin" />
                      ) : (
                        <Check size={14} />
                      )}
                      <span>
                        {t.clustersApplySelected} ({selectedOccKeys.size})
                      </span>
                    </button>
                  </div>

                  <div className="cluster-fix-options">
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={includeVerified}
                        onChange={(e) => setIncludeVerified(e.target.checked)}
                      />
                      <span>{t.replaceIncludeVerified}</span>
                    </label>
                    <button
                      type="button"
                      className="mini-link-btn"
                      onClick={toggleAllOccs}
                    >
                      {selectedOccKeys.size >= selectableOccs.length ? (
                        <>
                          <Square size={13} />
                          <span>{t.clustersDeselectAll}</span>
                        </>
                      ) : (
                        <>
                          <CheckSquare size={13} />
                          <span>{t.clustersSelectAll}</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                <div className="cluster-occ-list">
                  {activeCluster.occurrences.map((occ) => {
                    const key = occKey(occ);
                    const isVerifiedLocked = occ.status === "verified" && !includeVerified;
                    const checked = selectedOccKeys.has(key);
                    const before = occ.text.slice(0, occ.start);
                    const match = occ.text.slice(occ.start, occ.end);
                    const after = occ.text.slice(occ.end);
                    return (
                      <div
                        key={`${key}-${occ.start}`}
                        className={checked ? "cluster-occ-card selected" : "cluster-occ-card"}
                      >
                        <div className="cluster-occ-head">
                          <label className="check-row">
                            <input
                              type="checkbox"
                              checked={checked}
                              disabled={isVerifiedLocked}
                              onChange={() => toggleOcc(occ)}
                            />
                            <span className="mono-num">
                              {occ.page_id} · {occ.line_id}
                            </span>
                          </label>
                          <div className="cluster-occ-badges">
                            {occ.conf !== null && (
                              <span className="mono-num muted">
                                {(occ.conf * 100).toFixed(0)}%
                              </span>
                            )}
                            <span className={`status-pill status-${occ.status}`}>
                              {occ.status}
                            </span>
                            <button
                              type="button"
                              className="mini-link-btn"
                              onClick={() => {
                                onJumpLine(occ.page_id, occ.line_id);
                                onClose();
                              }}
                            >
                              {t.clustersOpenLine}
                            </button>
                          </div>
                        </div>

                        <img
                          className="cluster-occ-crop"
                          src={apiUrl(
                            `/api/pages/${encodeURIComponent(occ.page_id)}/lines/${encodeURIComponent(occ.line_id)}/crop?pad=6`
                          )}
                          alt={occ.line_id}
                          loading="lazy"
                        />

                        <div className="cluster-occ-text">
                          {before}
                          <mark className="cluster-mark">{match}</mark>
                          {after}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </ModalFrame>
  );
}
