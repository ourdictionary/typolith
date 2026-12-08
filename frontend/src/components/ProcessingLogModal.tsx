import { Clock, Loader2, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type { LangCode, ProcessingLogResponse } from "../types";
import { ModalFrame } from "./Modals";

interface ProcessingLogModalProps {
  t: Messages;
  lang: LangCode;
  activePageId: string | null;
  onClose: () => void;
}

function formatTimestamp(iso: string): string {
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return iso;
  }
}

function formatOperation(op: string, t: Messages): string {
  switch (op) {
    case "segment":
      return t.processingLogOpSegment;
    case "ocr":
      return t.processingLogOpOcr;
    case "enhance":
      return t.processingLogOpEnhance;
    case "audit":
      return t.processingLogOpAudit;
    case "export":
      return t.processingLogOpExport;
    case "import":
      return t.processingLogOpImport;
    default:
      return op;
  }
}

export function ProcessingLogModal({
  t,
  lang,
  activePageId,
  onClose,
}: ProcessingLogModalProps) {
  const [scope, setScope] = useState<"all" | "page">("all");
  const [loading, setLoading] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [data, setData] = useState<ProcessingLogResponse | null>(null);

  const loadLog = useCallback(async () => {
    setLoading(true);
    setErrMsg(null);
    try {
      const params = new URLSearchParams({ limit: "200" });
      if (scope === "page" && activePageId) {
        params.set("page_id", activePageId);
      }
      const res = await fetch(apiUrl(`/api/project/processing-log?${params.toString()}`));
      if (!res.ok) {
        throw await extractApiError(res, lang, "project");
      }
      const payload = (await res.json()) as ProcessingLogResponse;
      setData(payload);
    } catch (err) {
      setErrMsg(formatUserError(err, lang, "project"));
    } finally {
      setLoading(false);
    }
  }, [scope, activePageId, lang]);

  useEffect(() => {
    void loadLog();
  }, [loadLog]);

  useEffect(() => {
    if (scope === "page" && !activePageId) {
      setScope("all");
    }
  }, [scope, activePageId]);

  const entries = data?.entries ?? [];
  const summary = data?.summary;
  const displayOps = scope === "page" ? entries.length : (summary?.total_entries ?? entries.length);
  const displayElapsedSec =
    scope === "page"
      ? entries.reduce((sum, item) => sum + (Number(item.elapsed_sec) || 0), 0)
      : (summary?.total_elapsed_sec ?? entries.reduce((sum, item) => sum + (Number(item.elapsed_sec) || 0), 0));
  const displayDevices =
    scope === "page"
      ? Array.from(new Set(entries.map((item) => item.device).filter(Boolean))).sort()
      : (summary?.devices_used ?? []);

  return (
    <ModalFrame
      title={t.processingLogTitle}
      subtitle={t.processingLogSubtitle}
      closeLabel={t.modalClose}
      onClose={onClose}
      wide
    >
      <div className="processing-log-toolbar">
        <div className="segmented-control" role="radiogroup" aria-label={t.processingLogTitle}>
          <button
            type="button"
            role="radio"
            aria-checked={scope === "all"}
            className={`seg-btn ${scope === "all" ? "active" : ""}`}
            onClick={() => setScope("all")}
          >
            {t.processingLogScopeAll}
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={scope === "page"}
            className={`seg-btn ${scope === "page" ? "active" : ""}`}
            disabled={!activePageId}
            onClick={() => setScope("page")}
          >
            {t.processingLogScopePage}
            {activePageId ? ` (${activePageId})` : ""}
          </button>
        </div>

        <button
          type="button"
          className="tb-btn"
          disabled={loading}
          onClick={() => void loadLog()}
        >
          {loading ? <Loader2 size={15} className="spin" /> : <RefreshCw size={15} />}
          <span>{t.processingLogRefresh}</span>
        </button>
      </div>

      {displayOps > 0 && (
        <div className="processing-log-summary">
          <span className="value-pill mono-num">
            {t.processingLogTotalOps}: {displayOps}
          </span>
          <span className="value-pill mono-num">
            <Clock size={12} style={{ marginRight: 4, verticalAlign: "-1px" }} />
            {t.processingLogTotalTime}: {displayElapsedSec.toFixed(2)}s
          </span>
          {displayDevices.map((dev) => (
            <span key={dev} className="provider-chip mono-num">
              {dev}
            </span>
          ))}
        </div>
      )}

      {errMsg && (
        <div className="selected-files-note" style={{ color: "var(--color-danger, #c62828)" }}>
          {errMsg}
        </div>
      )}

      {!loading && entries.length === 0 ? (
        <div className="selected-files-note">{t.processingLogEmpty}</div>
      ) : (
        <div className="processing-log-table-wrap">
          <table className="processing-log-table">
            <thead>
              <tr>
                <th>{t.processingLogColTime}</th>
                <th>{t.processingLogColOp}</th>
                <th>{t.processingLogColPage}</th>
                <th>{t.processingLogColModel}</th>
                <th>{t.processingLogColDevice}</th>
                <th>{t.processingLogColDuration}</th>
                <th>{t.processingLogColLines}</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => {
                const pageLabel =
                  entry.page_id ??
                  (entry.page_ids.length > 0 ? `${entry.page_ids.length} ${t.pagesCount}` : "—");
                const modelLabel = entry.model_id || entry.model_file || entry.engine;
                const providersTip =
                  entry.providers && entry.providers.length > 0
                    ? entry.providers.join(", ")
                    : entry.device;
                return (
                  <tr key={entry.id}>
                    <td className="mono-num" title={entry.timestamp}>
                      {formatTimestamp(entry.timestamp)}
                    </td>
                    <td>{formatOperation(entry.operation, t)}</td>
                    <td className="mono-num">{pageLabel}</td>
                    <td title={`${entry.engine}${entry.model_file ? ` (${entry.model_file})` : ""}`}>
                      {modelLabel}
                    </td>
                    <td title={providersTip}>
                      <span className="provider-chip mono-num">{entry.device}</span>
                    </td>
                    <td className="mono-num">{entry.elapsed_sec.toFixed(2)}s</td>
                    <td className="mono-num">{entry.lines_processed}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </ModalFrame>
  );
}
