import {
  BookOpen,
  Code2,
  Cpu,
  Download,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FolderUp,
  GraduationCap,
  RefreshCw,
  ReplaceAll,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  EnginesInfo,
  ExportFormat,
  ProjectInfo,
  ReplaceResponse,
  ScriptProfile,
  TrainPreview,
} from "../types";

interface ModalFrameProps {
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
  wide?: boolean;
}

function ModalFrame({ title, subtitle, onClose, children, wide }: ModalFrameProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div
        className={wide ? "modal-card modal-wide" : "modal-card"}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <p className="modal-sub">{subtitle}</p>}
          </div>
          <button type="button" className="tb-icon-btn" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <div className="modal-body">{children}</div>
      </div>
    </div>
  );
}

/* ---------------- Import Modal ---------------- */

interface ImportModalProps {
  t: Messages;
  busy: boolean;
  onClose: () => void;
  onUploadFiles: (files: FileList, dpi: number, markVerified: boolean) => Promise<void>;
  onImportPath: (path: string, dpi: number) => Promise<void>;
}

export function ImportModal({
  t,
  busy,
  onClose,
  onUploadFiles,
  onImportPath,
}: ImportModalProps) {
  const [selectedFiles, setSelectedFiles] = useState<FileList | null>(null);
  const [dpi, setDpi] = useState(300);
  const [markVerified, setMarkVerified] = useState(false);
  const [localPath, setLocalPath] = useState("");

  return (
    <ModalFrame title={t.importTitle} onClose={onClose}>
      <div className="import-drop-panel">
        <UploadCloud size={32} className="muted" />
        <p>{t.importDropText}</p>
        <label className="btn-primary file-picker-label">
          <span>{t.importChooseFiles}</span>
          <input
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp,.pdf,.djvu,.zip,.xml"
            onChange={(e) => setSelectedFiles(e.target.files)}
            hidden
          />
        </label>
        {selectedFiles && selectedFiles.length > 0 && (
          <div className="selected-files-note mono-num">
            {t.importSelectedCount} {selectedFiles.length}
          </div>
        )}
      </div>

      <div className="form-grid-2">
        <label className="field">
          <span>{t.importDpiLabel}</span>
          <input
            type="number"
            min={72}
            max={1200}
            value={dpi}
            onChange={(e) => setDpi(Number(e.target.value) || 300)}
          />
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={markVerified}
            onChange={(e) => setMarkVerified(e.target.checked)}
          />
          <span>{t.importMarkVerified}</span>
        </label>
      </div>

      <div className="modal-actions-row">
        <button
          type="button"
          className="btn-primary"
          disabled={busy || !selectedFiles || selectedFiles.length === 0}
          onClick={async () => {
            if (selectedFiles) {
              await onUploadFiles(selectedFiles, dpi, markVerified);
              onClose();
            }
          }}
        >
          <UploadCloud size={16} />
          <span>{t.importRunUpload}</span>
        </button>
      </div>

      <div className="modal-divider" />

      <label className="field">
        <span>{t.importPathLabel}</span>
        <div className="inline-input-row">
          <input
            type="text"
            value={localPath}
            onChange={(e) => setLocalPath(e.target.value)}
            placeholder="/path/to/scans_or_book.pdf"
          />
          <button
            type="button"
            className="tb-btn"
            disabled={busy || !localPath.trim()}
            onClick={async () => {
              await onImportPath(localPath.trim(), dpi);
              onClose();
            }}
          >
            <FolderUp size={16} />
            <span>{t.importRunPath}</span>
          </button>
        </div>
      </label>
    </ModalFrame>
  );
}

/* ---------------- Export Modal ---------------- */

interface ExportModalProps {
  t: Messages;
  busy: boolean;
  initialFormat: ExportFormat;
  onClose: () => void;
  onExport: (fmt: ExportFormat, dpi: number, onlyVerified: boolean) => Promise<void>;
}

const EXPORT_CARDS: Array<{
  id: ExportFormat;
  title: string;
  ext: string;
  descRu: string;
  descEn: string;
  Icon: React.ComponentType<{ size?: number }>;
}> = [
  {
    id: "pdf",
    title: "Searchable PDF",
    ext: ".pdf",
    descRu: "Скан + невидимый векторный слой ActualText с поиском титл и греческого.",
    descEn: "Scan with hidden ActualText layer for Unicode & diacritics search.",
    Icon: FileText,
  },
  {
    id: "alto",
    title: "ALTO 4.4 XML",
    ext: ".zip",
    descRu: "Библиотечный стандарт координат слов/строк для OCR-D и Kitodo.",
    descEn: "Archival library layout XML with word coordinates for OCR-D.",
    Icon: FileCode2,
  },
  {
    id: "tei",
    title: "TEI P5 XML",
    ext: ".tei.xml",
    descRu: "Академическое издание с facsimile/zone и разметкой киновари.",
    descEn: "Scholarly TEI P5 edition with facsimile zones and rubrication.",
    Icon: Code2,
  },
  {
    id: "docx",
    title: "Word (DOCX)",
    ext: ".docx",
    descRu: "Редактируемый документ с киноварью #A92626 и шрифтом Ponomar.",
    descEn: "Word document preserving rubrication spans and Ponomar typography.",
    Icon: BookOpen,
  },
  {
    id: "markdown",
    title: "Markdown",
    ext: ".md",
    descRu: "Чистый структурированный текст с пагинацией и стилями.",
    descEn: "Clean structured Markdown with regions and inline emphasis.",
    Icon: FileSpreadsheet,
  },
  {
    id: "pagexml",
    title: "PAGE XML 2019",
    ext: ".zip",
    descRu: "Полный канонический набор PAGE XML страниц и манифеста.",
    descEn: "Canonical PAGE XML 2019-07-15 archive compatible with Transkribus.",
    Icon: FileCode2,
  },
  {
    id: "train-bundle",
    title: "Kraken Train Bundle",
    ext: ".zip",
    descRu: "Кропы, *.gt.txt, page-disjoint списки, скрипт ketos и Colab.",
    descEn: "Line crops, ground truth, page-disjoint split & ketos scripts.",
    Icon: GraduationCap,
  },
];

export function ExportModal({
  t,
  busy,
  initialFormat,
  onClose,
  onExport,
}: ExportModalProps) {
  const [selected, setSelected] = useState<ExportFormat>(initialFormat);
  const [dpi, setDpi] = useState(300);
  const [onlyVerified, setOnlyVerified] = useState(true);
  const isRu = t.exportBtn === "Экспорт";

  return (
    <ModalFrame title={t.exportTitle} subtitle={t.exportSub} onClose={onClose} wide>
      <div className="export-grid">
        {EXPORT_CARDS.map(({ id, title, ext, descRu, descEn, Icon }) => (
          <button
            key={id}
            type="button"
            className={selected === id ? "export-card active" : "export-card"}
            onClick={() => setSelected(id)}
          >
            <div className="export-card-top">
              <Icon size={17} />
              <strong>{title}</strong>
              <span className="export-ext mono-num">{ext}</span>
            </div>
            <p>{isRu ? descRu : descEn}</p>
          </button>
        ))}
      </div>

      <div className="form-grid-2">
        <label className="field">
          <span>{t.exportDpi}</span>
          <input
            type="number"
            min={72}
            max={1200}
            value={dpi}
            onChange={(e) => setDpi(Number(e.target.value) || 300)}
          />
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={onlyVerified}
            onChange={(e) => setOnlyVerified(e.target.checked)}
          />
          <span>{t.exportOnlyVerified}</span>
        </label>
      </div>

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={busy}
          onClick={async () => {
            await onExport(selected, dpi, onlyVerified);
            onClose();
          }}
        >
          <Download size={15} />
          <span>{t.exportRun}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- VLM Modal ---------------- */

interface VlmModalProps {
  t: Messages;
  busy: boolean;
  baseUrl: string;
  model: string;
  threshold: string;
  onChangeBaseUrl: (v: string) => void;
  onChangeModel: (v: string) => void;
  onChangeThreshold: (v: string) => void;
  onRunVerify: (forceAll: boolean) => Promise<void>;
  onClose: () => void;
}

export function VlmModal({
  t,
  busy,
  baseUrl,
  model,
  threshold,
  onChangeBaseUrl,
  onChangeModel,
  onChangeThreshold,
  onRunVerify,
  onClose,
}: VlmModalProps) {
  const [forceAll, setForceAll] = useState(false);

  return (
    <ModalFrame title={t.vlmTitle} subtitle={t.vlmSub} onClose={onClose}>
      <label className="field">
        <span>{t.vlmUrl}</span>
        <input
          type="text"
          value={baseUrl}
          onChange={(e) => onChangeBaseUrl(e.target.value)}
          placeholder="http://127.0.0.1:8000/v1"
        />
      </label>

      <div className="form-grid-2">
        <label className="field">
          <span>{t.vlmModel}</span>
          <input
            type="text"
            value={model}
            onChange={(e) => onChangeModel(e.target.value)}
            placeholder="Qwen/Qwen3-VL-8B-Instruct"
          />
        </label>
        <label className="field">
          <span>{t.vlmThreshold}</span>
          <input
            type="text"
            value={threshold}
            onChange={(e) => onChangeThreshold(e.target.value)}
          />
        </label>
      </div>

      <label className="checkbox-field">
        <input
          type="checkbox"
          checked={forceAll}
          onChange={(e) => setForceAll(e.target.checked)}
        />
        <span>{t.vlmForceAll}</span>
      </label>

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={busy}
          onClick={async () => {
            await onRunVerify(forceAll);
            onClose();
          }}
        >
          <Sparkles size={15} />
          <span>{t.vlmRun}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- Train Bundle Modal ---------------- */

interface TrainModalProps {
  t: Messages;
  busy: boolean;
  onDownloadBundle: (onlyVerified: boolean) => Promise<void>;
  onClose: () => void;
}

export function TrainModal({ t, busy, onDownloadBundle, onClose }: TrainModalProps) {
  const [onlyVerified, setOnlyVerified] = useState(true);
  const [preview, setPreview] = useState<TrainPreview | null>(null);

  useEffect(() => {
    fetch(apiUrl(`/api/train-preview?only_verified=${onlyVerified}&val_ratio=0.15`))
      .then((r) => r.json())
      .then((data: TrainPreview) => setPreview(data))
      .catch(() => setPreview(null));
  }, [onlyVerified]);

  return (
    <ModalFrame title={t.trainTitle} subtitle={t.trainSub} onClose={onClose}>
      <label className="checkbox-field">
        <input
          type="checkbox"
          checked={onlyVerified}
          onChange={(e) => setOnlyVerified(e.target.checked)}
        />
        <span>{t.exportOnlyVerified}</span>
      </label>

      {preview && (
        <div className="train-metrics-grid">
          <div className="metric-box">
            <span className="metric-label">{t.trainEligiblePages}</span>
            <strong className="mono-num">{preview.eligible_pages}</strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">{t.trainTrainSplit}</span>
            <strong className="mono-num">
              {preview.train_lines} ({preview.train_pages.length} pp.)
            </strong>
          </div>
          <div className="metric-box">
            <span className="metric-label">{t.trainValSplit}</span>
            <strong className="mono-num">
              {preview.val_lines} ({preview.val_pages.length} pp.)
            </strong>
          </div>
        </div>
      )}

      {preview?.warning === "single_page_no_val" && (
        <div className="warn-box">{t.trainSinglePageWarn}</div>
      )}
      {preview?.warning === "no_eligible_lines" && (
        <div className="warn-box">{t.trainNoLinesWarn}</div>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={busy || !preview || preview.eligible_lines === 0}
          onClick={async () => {
            await onDownloadBundle(onlyVerified);
            onClose();
          }}
        >
          <GraduationCap size={15} />
          <span>{t.trainDownload}</span>
        </button>
      </div>
    </ModalFrame>
  );
}

/* ---------------- Settings Drawer ---------------- */

interface SettingsDrawerProps {
  t: Messages;
  project: ProjectInfo | null;
  engines: EnginesInfo | null;
  busy: boolean;
  onSaveProject: (payload: {
    name: string;
    script_profile: ScriptProfile;
    raise_top_px: number;
  }) => Promise<void>;
  onReindex: () => Promise<void>;
  onClose: () => void;
}

export function SettingsDrawer({
  t,
  project,
  engines,
  busy,
  onSaveProject,
  onReindex,
  onClose,
}: SettingsDrawerProps) {
  const [name, setName] = useState(project?.manifest.name ?? "");
  const [profile, setProfile] = useState<ScriptProfile>(
    (project?.manifest.script_profile as ScriptProfile) || "cu-synodal"
  );
  const [raiseTop, setRaiseTop] = useState(project?.manifest.raise_top_px ?? 52);

  useEffect(() => {
    if (project) {
      setName(project.manifest.name);
      setProfile((project.manifest.script_profile as ScriptProfile) || "cu-synodal");
      setRaiseTop(project.manifest.raise_top_px);
    }
  }, [project]);

  return (
    <div className="drawer-backdrop" onMouseDown={onClose}>
      <aside className="settings-drawer" onMouseDown={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>{t.settingsTitleFull}</h2>
          <button type="button" className="tb-icon-btn" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="drawer-body">
          <label className="field">
            <span>{t.projectName}</span>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
          </label>

          <label className="field">
            <span>{t.scriptProfile}</span>
            <select
              value={profile}
              onChange={(e) => setProfile(e.target.value as ScriptProfile)}
            >
              <option value="cu-synodal">cu-synodal (Church Slavonic)</option>
              <option value="pre-1918">pre-1918 (Pre-reform Cyrillic)</option>
              <option value="polytonic">polytonic (Ancient / Polytonic Greek)</option>
            </select>
          </label>

          <label className="field">
            <span>
              {t.raiseTopSetting}: <strong className="mono-num">{raiseTop} px</strong>
            </span>
            <input
              type="range"
              min={0}
              max={120}
              value={raiseTop}
              onChange={(e) => setRaiseTop(Number(e.target.value))}
            />
            <small className="muted">{t.raiseTopHelp}</small>
          </label>

          <div className="drawer-actions">
            <button
              type="button"
              className="btn-primary"
              disabled={busy || !name.trim()}
              onClick={() =>
                void onSaveProject({
                  name: name.trim(),
                  script_profile: profile,
                  raise_top_px: raiseTop,
                })
              }
            >
              {t.saveSettings}
            </button>
            <button type="button" className="tb-btn" disabled={busy} onClick={() => void onReindex()}>
              <RefreshCw size={14} />
              <span>{t.reindexBtn}</span>
            </button>
          </div>

          <div className="modal-divider" />

          <h3>{t.enginesStatus}</h3>
          {engines && (
            <div className="engines-list">
              <div className="engine-row">
                <span>Layout: Projection</span>
                <span className="pill-ok">Ready</span>
              </div>
              <div className="engine-row">
                <span>Layout: Kraken blla</span>
                <span className={engines.layout.blla ? "pill-ok" : "pill-muted"}>
                  {engines.layout.blla ? "Ready" : t.notInstalled}
                </span>
              </div>
              <div className="engine-row">
                <span>Optical: ONNX Runtime</span>
                <span className={engines.optical.onnxruntime ? "pill-ok" : "pill-muted"}>
                  {engines.optical.onnxruntime
                    ? engines.optical.onnx_providers.join(", ")
                    : t.notInstalled}
                </span>
              </div>
              <div className="engine-row">
                <span>Optical: Kraken</span>
                <span className={engines.optical.kraken ? "pill-ok" : "pill-muted"}>
                  {engines.optical.kraken ? "Ready" : t.notInstalled}
                </span>
              </div>
            </div>
          )}

          <h3>{t.modelsSection}</h3>
          <div className="models-box">
            {engines && engines.local_models.length > 0 ? (
              engines.local_models.map((m) => (
                <div key={m} className="model-item mono-num">
                  <Cpu size={13} />
                  <span>{m.split("/").pop()}</span>
                </div>
              ))
            ) : (
              <p className="muted">{t.noLocalModels}</p>
            )}

            {engines?.registry.models.map((entry) => (
              <div key={entry.id} className="registry-entry">
                <strong>{entry.title}</strong>
                <span className="mono-num">
                  {entry.script_profile} · raise_top={entry.raise_top_px}px
                </span>
                {entry.notes && <small>{entry.notes}</small>}
              </div>
            ))}

            <code className="code-hint">{t.onnxHint}</code>
          </div>
        </div>
      </aside>
    </div>
  );
}

/* ---------------- Shortcuts Modal ---------------- */

export function ShortcutsModal({ t, onClose }: { t: Messages; onClose: () => void }) {
  return (
    <ModalFrame title={t.shortcutsHeading} onClose={onClose}>
      <div className="shortcuts-table">
        {t.shortcuts.map(([keys, desc]) => (
          <div key={keys} className="shortcut-row">
            <kbd>{keys}</kbd>
            <span>{desc}</span>
          </div>
        ))}
      </div>
    </ModalFrame>
  );
}

/* ---------------- Find & Replace Modal ---------------- */

interface ReplaceModalProps {
  t: Messages;
  activePageId: string | null;
  onAfterApply: (affectedPageUpdated: boolean, res: ReplaceResponse) => Promise<void>;
  onClose: () => void;
}

export function ReplaceModal({
  t,
  activePageId,
  onAfterApply,
  onClose,
}: ReplaceModalProps) {
  const [find, setFind] = useState("");
  const [replace, setReplace] = useState("");
  const [scope, setScope] = useState<"page" | "project">(activePageId ? "project" : "project");
  const [caseSensitive, setCaseSensitive] = useState(true);
  const [regex, setRegex] = useState(false);
  const [includeVerified, setIncludeVerified] = useState(false);
  const [running, setRunning] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [preview, setPreview] = useState<ReplaceResponse | null>(null);

  async function runReplace(dryRun: boolean) {
    if (!find) return;
    setRunning(true);
    setErrMsg(null);
    try {
      const res = await fetch(apiUrl("/api/replace"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          find,
          replace,
          regex,
          case_sensitive: caseSensitive,
          scope,
          page_id: scope === "page" ? activePageId : null,
          include_verified: includeVerified,
          dry_run: dryRun,
        }),
      });
      const data = (await res.json()) as ReplaceResponse & { detail?: string };
      if (!res.ok) {
        throw new Error(data.detail || `Replace failed (${res.status})`);
      }
      setPreview(data);
      if (!dryRun) {
        await onAfterApply(data.matched_lines > 0, data);
        onClose();
      }
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  return (
    <ModalFrame title={t.replaceTitle} onClose={onClose} wide>
      <div className="form-grid-2">
        <label className="field">
          <span>{t.replaceFind}</span>
          <input
            type="text"
            autoFocus
            value={find}
            onChange={(e) => setFind(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void runReplace(true);
              }
            }}
          />
        </label>
        <label className="field">
          <span>{t.replaceWith}</span>
          <input
            type="text"
            value={replace}
            onChange={(e) => setReplace(e.target.value)}
          />
        </label>
      </div>

      <div className="replace-options-row">
        <div className="segmented-control">
          <button
            type="button"
            disabled={!activePageId}
            className={scope === "page" ? "seg-btn active" : "seg-btn"}
            onClick={() => setScope("page")}
          >
            {t.replaceScopePage}
          </button>
          <button
            type="button"
            className={scope === "project" ? "seg-btn active" : "seg-btn"}
            onClick={() => setScope("project")}
          >
            {t.replaceScopeProject}
          </button>
        </div>

        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={caseSensitive}
            onChange={(e) => setCaseSensitive(e.target.checked)}
          />
          <span>{t.replaceCaseSensitive}</span>
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={regex}
            onChange={(e) => setRegex(e.target.checked)}
          />
          <span>{t.replaceRegex}</span>
        </label>
        <label className="checkbox-field">
          <input
            type="checkbox"
            checked={includeVerified}
            onChange={(e) => setIncludeVerified(e.target.checked)}
          />
          <span>{t.replaceIncludeVerified}</span>
        </label>
      </div>

      {errMsg && <div className="warn-box">{errMsg}</div>}

      {preview && (
        <>
          <div className="replace-stats-grid">
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsMatched}</span>
              <strong className="mono-num">{preview.matched_lines}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsTotal}</span>
              <strong className="mono-num">{preview.total_replacements}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsPages}</span>
              <strong className="mono-num">{preview.pages_affected}</strong>
            </div>
            <div className="metric-box">
              <span className="metric-label">{t.replaceStatsSkipped}</span>
              <strong className="mono-num">{preview.skipped_verified}</strong>
            </div>
          </div>

          {preview.previews.length === 0 ? (
            <p className="muted">{t.replaceNoMatches}</p>
          ) : (
            <div className="replace-preview-list">
              {preview.previews.map((item) => (
                <div key={`${item.page_id}-${item.line_id}`} className="replace-preview-row">
                  <div className="replace-preview-meta mono-num">
                    <span>{item.page_id}</span>
                    <span>{item.line_id}</span>
                  </div>
                  <div className="replace-before archival-text">{item.before}</div>
                  <div className="replace-after archival-text">{item.after}</div>
                </div>
              ))}
              {preview.truncated_previews > 0 && (
                <div className="muted mono-num">
                  {t.replaceTruncatedNote} {preview.truncated_previews}
                </div>
              )}
            </div>
          )}
        </>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="tb-btn"
          disabled={running || !find}
          onClick={() => void runReplace(true)}
        >
          <span>{t.replacePreviewBtn}</span>
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={running || !find}
          onClick={() => void runReplace(false)}
        >
          <ReplaceAll size={15} />
          <span>{t.replaceApplyBtn}</span>
        </button>
      </div>
    </ModalFrame>
  );
}
