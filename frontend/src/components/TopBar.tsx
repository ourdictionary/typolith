import {
  AlignLeft,
  ChevronDown,
  Columns2,
  Cpu,
  Download,
  FilePlus2,
  GraduationCap,
  HelpCircle,
  Maximize2,
  Moon,
  Redo2,
  ScanText,
  Settings2,
  Sparkles,
  Sun,
  Undo2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Messages } from "../i18n";
import type {
  EnginesInfo,
  LangCode,
  LayoutBackend,
  ProjectInfo,
  ThemeMode,
  WorkspaceMode,
} from "../types";

interface TopBarProps {
  project: ProjectInfo | null;
  engines: EnginesInfo | null;
  activePageId: string | null;
  pageHasLines: boolean;
  layoutBackend: LayoutBackend;
  selectedModel: string;
  busyAction: string | null;
  workspaceMode: WorkspaceMode;
  canUndo: boolean;
  canRedo: boolean;
  theme: ThemeMode;
  lang: LangCode;
  t: Messages;
  onChangeLayoutBackend: (b: LayoutBackend) => void;
  onChangeSelectedModel: (m: string) => void;
  onSegmentCurrent: () => void;
  onSegmentAll: () => void;
  onRecognizeCurrent: () => void;
  onRecognizeAll: () => void;
  onOpenImport: () => void;
  onOpenVlm: () => void;
  onOpenExport: () => void;
  onOpenTrain: () => void;
  onOpenSettings: () => void;
  onOpenShortcuts: () => void;
  onJumpFlagged: () => void;
  onChangeWorkspaceMode: (m: WorkspaceMode) => void;
  onUndo: () => void;
  onRedo: () => void;
  onToggleTheme: () => void;
  onToggleLang: () => void;
}

export function TopBar({
  project,
  engines,
  activePageId,
  pageHasLines,
  layoutBackend,
  selectedModel,
  busyAction,
  workspaceMode,
  canUndo,
  canRedo,
  theme,
  lang,
  t,
  onChangeLayoutBackend,
  onChangeSelectedModel,
  onSegmentCurrent,
  onSegmentAll,
  onRecognizeCurrent,
  onRecognizeAll,
  onOpenImport,
  onOpenVlm,
  onOpenExport,
  onOpenTrain,
  onOpenSettings,
  onOpenShortcuts,
  onJumpFlagged,
  onChangeWorkspaceMode,
  onUndo,
  onRedo,
  onToggleTheme,
  onToggleLang,
}: TopBarProps) {
  const [openMenu, setOpenMenu] = useState<"segment" | "recognize" | null>(null);
  const menuHostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocClick = (evt: MouseEvent) => {
      if (menuHostRef.current && !menuHostRef.current.contains(evt.target as Node)) {
        setOpenMenu(null);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, []);

  const stats = project?.stats;
  const totalLines = stats?.lines ?? 0;
  const verifiedPct = totalLines > 0 ? ((stats?.verified ?? 0) / totalLines) * 100 : 0;
  const flaggedPct = totalLines > 0 ? ((stats?.flagged ?? 0) / totalLines) * 100 : 0;

  return (
    <header className="studio-topbar" ref={menuHostRef}>
      <div className="topbar-brand">
        <div className="brand-mark" aria-hidden="true">
          <svg width="30" height="30" viewBox="0 0 32 32">
            <rect width="32" height="32" rx="7" fill="var(--accent)" />
            <path d="M8 9h16v3h-6.5v12h-3V12H8V9z" fill="#F6F5F1" />
            <circle cx="22.5" cy="22.5" r="2.6" fill="var(--rubric)" />
          </svg>
        </div>
        <div className="brand-titles">
          <div className="brand-row">
            <span className="brand-name">Typolith</span>
            {project && (
              <span className="profile-badge">{project.manifest.script_profile}</span>
            )}
          </div>
          <span className="project-name-sub">
            {project ? project.manifest.name : t.appSubtitle}
          </span>
        </div>

        {project && stats && (
          <div className="project-progress-box" title={`${stats.verified}/${stats.lines} ${t.verifiedOf}`}>
            <div className="progress-labels">
              <span className="mono-num">
                {stats.verified}/{stats.lines}
              </span>
              <span className="progress-caption">{t.verifiedOf}</span>
              {stats.flagged > 0 && (
                <button
                  type="button"
                  className="flagged-mini-btn mono-num"
                  onClick={onJumpFlagged}
                  title={t.jumpFlaggedTitle}
                >
                  {stats.flagged} {t.flaggedCount}
                </button>
              )}
            </div>
            <div className="progress-track">
              <div className="progress-fill-verified" style={{ width: `${verifiedPct}%` }} />
              <div className="progress-fill-flagged" style={{ width: `${flaggedPct}%` }} />
            </div>
          </div>
        )}
      </div>

      <div className="topbar-pipeline">
        <button
          type="button"
          className="tb-btn"
          disabled={busyAction !== null}
          onClick={onOpenImport}
          title={t.importBtn}
        >
          <FilePlus2 size={16} />
          <span>{t.importBtn}</span>
        </button>

        <div className="dropdown-anchor">
          <button
            type="button"
            className="tb-btn tb-btn-accent"
            disabled={busyAction !== null}
            onClick={() => setOpenMenu((m) => (m === "segment" ? null : "segment"))}
            title={t.segmentBtn}
          >
            <ScanText size={16} />
            <span>{busyAction === "segment" ? "..." : t.segmentBtn}</span>
            <ChevronDown size={14} />
          </button>
          {openMenu === "segment" && (
            <div className="popover-menu">
              <div className="popover-label">{t.segmentEngineLabel}</div>
              <select
                className="popover-select"
                value={layoutBackend}
                onChange={(e) => onChangeLayoutBackend(e.target.value as LayoutBackend)}
              >
                <option value="auto">{t.engineAuto}</option>
                <option value="projection">{t.engineProjection}</option>
                <option value="blla" disabled={!engines?.layout.blla}>
                  {t.engineBlla}
                  {engines?.layout.blla ? "" : ` (${t.notInstalled})`}
                </option>
              </select>
              <div className="popover-sep" />
              <button
                type="button"
                className="popover-item"
                disabled={!activePageId || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentCurrent();
                }}
              >
                {t.segmentPage}
              </button>
              <button
                type="button"
                className="popover-item"
                disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentAll();
                }}
              >
                {t.segmentAll}
              </button>
            </div>
          )}
        </div>

        <div className="dropdown-anchor">
          <button
            type="button"
            className="tb-btn"
            disabled={busyAction !== null}
            onClick={() => setOpenMenu((m) => (m === "recognize" ? null : "recognize"))}
            title={t.recognizeBtn}
          >
            <Cpu size={16} />
            <span>{busyAction === "ocr" || busyAction === "verify" ? "..." : t.recognizeBtn}</span>
            <ChevronDown size={14} />
          </button>
          {openMenu === "recognize" && (
            <div className="popover-menu">
              <div className="popover-label">{t.recognizeOpticalSection}</div>
              {engines && engines.local_models.length > 0 ? (
                <>
                  <select
                    className="popover-select"
                    value={selectedModel}
                    onChange={(e) => onChangeSelectedModel(e.target.value)}
                  >
                    {engines.local_models.map((m) => (
                      <option key={m} value={m}>
                        {m.split("/").pop() ?? m}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="popover-item"
                    disabled={!activePageId || !pageHasLines || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeCurrent();
                    }}
                  >
                    {t.recognizePage}
                  </button>
                  <button
                    type="button"
                    className="popover-item"
                    disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeAll();
                    }}
                  >
                    {t.recognizeAll}
                  </button>
                  <div className="popover-sep" />
                  <button
                    type="button"
                    className="popover-item"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenSettings();
                    }}
                  >
                    + {t.addModelBtn}
                  </button>
                </>
              ) : (
                <div className="popover-empty">
                  <p>{t.noLocalModels}</p>
                  <button
                    type="button"
                    className="popover-item"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenSettings();
                    }}
                  >
                    + {t.addModelBtn}
                  </button>
                </div>
              )}
              <div className="popover-sep" />
              <div className="popover-label">{t.recognizeVlmSection}</div>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={!activePageId || !pageHasLines || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onOpenVlm();
                }}
              >
                <Sparkles size={14} />
                <span>{t.recognizeVlmAction}</span>
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          className="tb-btn"
          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
          onClick={onOpenExport}
          title={t.exportBtn}
        >
          <Download size={16} />
          <span>{t.exportBtn}</span>
        </button>

        <button
          type="button"
          className="tb-btn"
          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
          onClick={onOpenTrain}
          title={t.trainBtn}
        >
          <GraduationCap size={16} />
          <span>{t.trainBtn}</span>
        </button>
      </div>

      <div className="topbar-right">
        <div className="segmented-control" role="group" aria-label="Workspace view">
          <button
            type="button"
            className={workspaceMode === "studio" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("studio")}
            title={t.modeStudio}
          >
            <Columns2 size={15} />
            <span>{t.modeStudio}</span>
          </button>
          <button
            type="button"
            className={workspaceMode === "focus" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("focus")}
            title={t.modeFocus}
          >
            <Maximize2 size={15} />
            <span>{t.modeFocus}</span>
          </button>
          <button
            type="button"
            className={workspaceMode === "reading" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("reading")}
            title={t.modeReading}
          >
            <AlignLeft size={15} />
            <span>{t.modeReading}</span>
          </button>
        </div>

        <div className="icon-btn-group">
          <button
            type="button"
            className="tb-icon-btn"
            disabled={!canUndo}
            onClick={onUndo}
            title={t.undoTitle}
          >
            <Undo2 size={17} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            disabled={!canRedo}
            onClick={onRedo}
            title={t.redoTitle}
          >
            <Redo2 size={17} />
          </button>
        </div>

        <div className="icon-btn-group">
          <button
            type="button"
            className="tb-icon-btn tb-lang-btn"
            onClick={onToggleLang}
            title="RU / EN"
          >
            {lang.toUpperCase()}
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onToggleTheme}
            title={theme === "light" ? t.themeDark : t.themeLight}
          >
            {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenShortcuts}
            title={t.shortcutsTitle}
          >
            <HelpCircle size={17} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenSettings}
            title={t.settingsTitle}
          >
            <Settings2 size={17} />
          </button>
        </div>
      </div>
    </header>
  );
}
