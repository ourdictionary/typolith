import { Loader2, Square } from "lucide-react";
import { useEffect, useState } from "react";
import type { Messages } from "../i18n";
import { formatDuration } from "../runtimeEstimate";
import type { LangCode } from "../types";

export interface ActivityState {
  kind:
    | "segment"
    | "ocr"
    | "enhance"
    | "styles"
    | "verify"
    | "import"
    | "export"
    | "reindex"
    | "settings"
    | "model-upload";
  label: string;
  detail?: string;
  current: number;
  total: number;
  startedAt: number;
  estimatedTotalMs: number | null;
  completedUnits: number;
  totalUnits: number;
  cancellable?: boolean;
}

interface ActivityBarProps {
  activity: ActivityState | null;
  lang: LangCode;
  t: Messages;
  stopping?: boolean;
  onCancel?: () => void;
}

export function ActivityBar({
  activity,
  lang,
  t,
  stopping = false,
  onCancel,
}: ActivityBarProps) {
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!activity) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 400);
    return () => window.clearInterval(id);
  }, [activity?.startedAt, Boolean(activity)]);

  if (!activity) return null;

  const elapsedMs = Math.max(0, now - activity.startedAt);
  const elapsedSec = elapsedMs / 1000;

  let remainingNode: string | null = null;
  if (activity.completedUnits > 0 && activity.totalUnits > activity.completedUnits) {
    const liveRemainingMs =
      (elapsedMs / activity.completedUnits) * (activity.totalUnits - activity.completedUnits);
    remainingNode = `${t.activityRemaining} ${formatDuration(liveRemainingMs / 1000, lang, true)}`;
  } else if (activity.estimatedTotalMs && activity.estimatedTotalMs > 0) {
    const estRemainingMs = activity.estimatedTotalMs - elapsedMs;
    if (estRemainingMs > 800) {
      remainingNode = `${t.activityRemaining} ${formatDuration(estRemainingMs / 1000, lang, true)}`;
    } else {
      remainingNode = t.activityAlmostDone;
    }
  }

  let pct: number | null = null;
  if (activity.totalUnits > 0) {
    const baseRatio = Math.min(1, activity.completedUnits / activity.totalUnits);
    let inFlightRatio = 0;
    if (activity.completedUnits < activity.totalUnits && activity.estimatedTotalMs && activity.estimatedTotalMs > 0) {
      const estRatio = elapsedMs / activity.estimatedTotalMs;
      inFlightRatio = Math.max(baseRatio, Math.min(0.92, estRatio));
    }
    const combined = Math.max(baseRatio, inFlightRatio);
    pct = Math.max(4, Math.min(100, Math.round(combined * 100)));
  }

  return (
    <div className="activity-bar" role="status" aria-live="polite">
      <div className="activity-left">
        <Loader2 size={16} className="spin activity-spinner" />
        <strong className="activity-label">{activity.label}</strong>
        {activity.detail && <span className="activity-detail">{activity.detail}</span>}
      </div>

      <div className="activity-right">
        <span className="activity-time mono-num">
          {t.activityElapsed} {formatDuration(elapsedSec, lang, false)}
          {remainingNode ? ` · ${remainingNode}` : ""}
        </span>
        {activity.cancellable && onCancel && (
          <button
            type="button"
            className="mini-action-btn activity-stop-btn"
            disabled={stopping}
            onClick={onCancel}
            title={t.stopBtn}
          >
            <Square size={11} />
            <span>{stopping ? t.stoppingBtn : t.stopBtn}</span>
          </button>
        )}
      </div>

      <div className="activity-progress-track">
        {pct !== null ? (
          <div className="activity-progress-fill" style={{ width: `${pct}%` }} />
        ) : (
          <div className="activity-progress-fill indeterminate" />
        )}
      </div>
    </div>
  );
}
