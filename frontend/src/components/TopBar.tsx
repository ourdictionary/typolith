import {
  AlignLeft,
  Check,
  ChevronDown,
  Columns2,
  Cpu,
  Download,
  FilePlus2,
  Files,
  FileText,
  Flame,
  FolderPlus,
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
import { useEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import type {
  EnginesInfo,
  LangCode,
  LayoutBackend,
  ProjectInfo,
  ThemeMode,
  WorkspaceMode,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { TypolithLogo } from "./TypolithLogo";

interface TopBarProps {
  appVersion: string;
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
  appVersion,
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
      const target = evt.target as HTMLElement | null;
      if (target?.closest('[data-typolith-portal="true"]')) return;
      if (menuHostRef.current && target && !menuHostRef.current.contains(target)) {
        setOpenMenu(null);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, []);

  const layoutOptions = useMemo<Array<SelectOption<LayoutBackend>>>(
    () => [
      { value: "auto", label: t.engineAuto },
      { value: "projection", label: t.engineProjection },
      {
        value: "blla",
        label: t.engineBlla,
        badge: engines?.layout.blla ? undefined : t.notInstalled,
        disabled: !engines?.layout.blla,
      },
    ],
    [t, engines?.layout.blla]
  );

  const modelOptions = useMemo<Array<SelectOption<string>>>(
    () =>
      (engines?.local_models ?? []).map((m) => ({
        value: m,
        label: m.split("/").pop() ?? m,
      })),
    [engines?.local_models]
  );

  const stats = project?.stats;
  const totalLines = stats?.lines ?? 0;
  const verifiedPct = totalLines > 0 ? ((stats?.verified ?? 0) / totalLines) * 100 : 0;
  const flaggedPct = totalLines > 0 ? ((stats?.flagged ?? 0) / totalLines) * 100 : 0;

  return (
    <header className="studio-topbar" ref={menuHostRef}>
      <div className="topbar-brand">
        <div className="brand-mark">
          <TypolithLogo width={27} height={40} />
        </div>
        <div className="brand-titles">
          <span className="brand-name">Typolith</span>
          <span className="brand-version mono-num">v{appVersion}</span>
        </div>
      </div>

      <div className="topbar-main">
        {project && stats && (
          <div
            className="project-progress-box"
            title={`${project.manifest.name} · ${stats.verified}/${stats.lines} ${t.verifiedOf}`}
          >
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
              <CustomSelect
                size="md"
                value={layoutBackend}
                options={layoutOptions}
                onChange={onChangeLayoutBackend}
                ariaLabel={t.segmentEngineLabel}
              />
              <div className="popover-sep" />
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={!activePageId || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentCurrent();
                }}
              >
                <FileText size={15} />
                <span>{t.segmentPage}</span>
              </button>
              <button
                type="button"
                className="popover-item popover-item-icon"
                disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                onClick={() => {
                  setOpenMenu(null);
                  onSegmentAll();
                }}
              >
                <Files size={15} />
                <span>{t.segmentAll}</span>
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
                  <CustomSelect
                    size="md"
                    value={selectedModel}
                    options={modelOptions}
                    onChange={onChangeSelectedModel}
                    ariaLabel={t.recognizeOpticalSection}
                  />
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    disabled={!activePageId || !pageHasLines || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeCurrent();
                    }}
                  >
                    <FileText size={15} />
                    <span>{t.recognizePage}</span>
                  </button>
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    disabled={(project?.stats.pages ?? 0) === 0 || busyAction !== null}
                    onClick={() => {
                      setOpenMenu(null);
                      onRecognizeAll();
                    }}
                  >
                    <Files size={15} />
                    <span>{t.recognizeAll}</span>
                  </button>
                  <div className="popover-sep" />
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenSettings();
                    }}
                  >
                    <FolderPlus size={15} />
                    <span>{t.addModelBtn}</span>
                  </button>
                </>
              ) : (
                <div className="popover-empty">
                  <p>{t.noLocalModels}</p>
                  <button
                    type="button"
                    className="popover-item popover-item-icon"
                    onClick={() => {
                      setOpenMenu(null);
                      onOpenSettings();
                    }}
                  >
                    <FolderPlus size={15} />
                    <span>{t.addModelBtn}</span>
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
                <Sparkles size={15} />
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
      </div>
    </header>
  );
}
