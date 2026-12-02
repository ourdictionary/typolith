import {
  AlignLeft,
  Check,
  ChevronDown,
  Columns2,
  Cpu,
  Download,
  FilePlus2,
  Flame,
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
  onSelectTheme: (mode: ThemeMode) => void;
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
  onSelectTheme,
  onToggleLang,
}: TopBarProps) {
  const [openMenu, setOpenMenu] = useState<"segment" | "recognize" | "theme" | null>(null);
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
          <svg width="34" height="34" viewBox="0 0 36 36">
            <rect
              x="0.5"
              y="0.5"
              width="35"
              height="35"
              rx="8"
              fill="var(--logo-bg)"
              stroke="var(--logo-border)"
              strokeWidth="1"
            />
            <path
              d="M9.5 29.5L13 24.5M9.5 29.5L11.2 23.2C14.2 17.5 19.6 11.4 27 6.5C24.5 14 20.6 20 14.5 24.8L9.5 29.5Z"
              fill="none"
              stroke="var(--logo-silver)"
              strokeWidth="1.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M10.5 28L26.8 6.8"
              stroke="var(--logo-silver)"
              strokeWidth="1.45"
              strokeLinecap="round"
            />
            <g stroke="var(--logo-gold)" strokeWidth="0.9" strokeOpacity="0.88" fill="none">
              <path d="M27 6.5L17.5 10.5L13 18L11.2 23.2" />
              <path d="M27 6.5L25.5 14.8L20.5 20.5L14.5 24.8" />
              <path d="M17.5 10.5L19.2 14.5L13 18L20.5 20.5L25.5 14.8L19.2 14.5Z" />
            </g>
            <circle cx="17.5" cy="10.5" r="1.5" fill="var(--logo-gold)" />
            <circle cx="25.5" cy="14.8" r="1.5" fill="var(--logo-gold)" />
            <circle cx="13" cy="18" r="1.3" fill="var(--logo-silver)" />
            <circle cx="20.5" cy="20.5" r="1.3" fill="var(--logo-gold)" />
            <circle cx="19.2" cy="14.5" r="1.05" fill="var(--logo-gold)" />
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
          <FilePlus2 size={17} />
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
            <ScanText size={17} />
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
            <Cpu size={17} />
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
          <Download size={17} />
          <span>{t.exportBtn}</span>
        </button>

        <button
          type="button"
          className="tb-btn"
          disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
          onClick={onOpenTrain}
          title={t.trainBtn}
        >
          <GraduationCap size={17} />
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
            <Columns2 size={16} />
            <span>{t.modeStudio}</span>
          </button>
          <button
            type="button"
            className={workspaceMode === "focus" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("focus")}
            title={t.modeFocus}
          >
            <Maximize2 size={16} />
            <span>{t.modeFocus}</span>
          </button>
          <button
            type="button"
            className={workspaceMode === "reading" ? "seg-btn active" : "seg-btn"}
            onClick={() => onChangeWorkspaceMode("reading")}
            title={t.modeReading}
          >
            <AlignLeft size={16} />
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
            <Undo2 size={18} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            disabled={!canRedo}
            onClick={onRedo}
            title={t.redoTitle}
          >
            <Redo2 size={18} />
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
          <div className="dropdown-anchor">
            <button
              type="button"
              className={theme === "slovesitsa" ? "tb-icon-btn tb-theme-slovesitsa" : "tb-icon-btn"}
              onClick={() => setOpenMenu((m) => (m === "theme" ? null : "theme"))}
              title={t.themeMenuTitle}
              aria-label={t.themeMenuTitle}
            >
              {theme === "light" ? (
                <Sun size={17} />
              ) : theme === "dark" ? (
                <Moon size={17} />
              ) : (
                <Flame size={17} />
              )}
            </button>
            {openMenu === "theme" && (
              <div className="popover-menu popover-menu-right theme-popover">
                <div className="popover-label">{t.themeMenuTitle}</div>
                {(
                  [
                    { id: "light", label: t.themeLight },
                    { id: "dark", label: t.themeDark },
                    { id: "slovesitsa", label: t.themeSlovesitsa },
                  ] as const
                ).map((item) => {
                  const active = theme === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={active ? "popover-item theme-option active" : "popover-item theme-option"}
                      onClick={() => {
                        onSelectTheme(item.id);
                        setOpenMenu(null);
                      }}
                    >
                      <span className={`theme-swatch swatch-${item.id}`} aria-hidden="true" />
                      <span className="theme-option-label">{item.label}</span>
                      {active && <Check size={14} className="theme-option-check" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenShortcuts}
            title={t.shortcutsTitle}
          >
            <HelpCircle size={18} />
          </button>
          <button
            type="button"
            className="tb-icon-btn"
            onClick={onOpenSettings}
            title={t.settingsTitle}
          >
            <Settings2 size={18} />
          </button>
        </div>
      </div>
    </header>
  );
}
