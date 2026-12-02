import {
  BookOpen,
  BookType,
  CheckCircle2,
  Code2,
  Cpu,
  Download,
  FileCode2,
  FileSpreadsheet,
  FileText,
  FolderUp,
  GraduationCap,
  Layers,
  RefreshCw,
  ReplaceAll,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
  Wrench,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  EnginesInfo,
  ExportFormat,
  FontPreset,
  PowerMode,
  ProjectInfo,
  QaIssueKind,
  QaReport,
  ReplaceResponse,
  ScriptProfile,
  TrainPreview,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";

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
  activePageId: string | null;
  selectedPageIds: string[];
  totalPages: number;
  onClose: () => void;
  onExport: (
    fmt: ExportFormat,
    dpi: number,
    onlyVerified: boolean,
    pageIds?: string[] | null
  ) => Promise<void>;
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
    descRu: "Редактируемый документ с киноварью #A92626 и историческим шрифтом.",
    descEn: "Word document preserving rubrication spans and historical typography.",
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
  activePageId,
  selectedPageIds,
  totalPages,
  onClose,
  onExport,
}: ExportModalProps) {
  const [selected, setSelected] = useState<ExportFormat>(initialFormat);
  const [scope, setScope] = useState<"all" | "selected" | "current">(
    selectedPageIds.length > 0 ? "selected" : "all"
  );
  const [dpi, setDpi] = useState(300);
  const [onlyVerified, setOnlyVerified] = useState(true);
  const isRu = t.exportBtn === "Экспорт";

  const scopeOptions = useMemo<Array<SelectOption<"all" | "selected" | "current">>>(() => {
    const opts: Array<SelectOption<"all" | "selected" | "current">> = [
      { value: "all", label: `${t.exportScopeAll} (${totalPages})` },
    ];
    if (selectedPageIds.length > 0) {
      opts.push({
        value: "selected",
        label: `${t.exportScopeSelected} (${selectedPageIds.length})`,
      });
    }
    if (activePageId) {
      opts.push({
        value: "current",
        label: `${t.exportScopeCurrent} (${activePageId})`,
      });
    }
    return opts;
  }, [t, totalPages, selectedPageIds.length, activePageId]);

  const resolvedPageIds: string[] | null =
    scope === "selected" && selectedPageIds.length > 0
      ? selectedPageIds
      : scope === "current" && activePageId
        ? [activePageId]
        : null;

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

      <label className="field">
        <span>{t.exportScopeLabel}</span>
        <CustomSelect
          size="md"
          value={scope}
          options={scopeOptions}
          onChange={setScope}
          ariaLabel={t.exportScopeLabel}
        />
      </label>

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
            await onExport(selected, dpi, onlyVerified, resolvedPageIds);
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

      {preview?.alphabet_coverage && preview.eligible_lines > 0 && (
        <div className="alphabet-coverage-box">
          <div className="coverage-head-row">
            <strong>{t.trainAlphabetTitle}</strong>
            <span className="mono-num muted">
              {t.trainUniqueChars}: {preview.alphabet_coverage.unique_chars} · {t.trainReadyChars}:{" "}
              {preview.alphabet_coverage.ready_chars}/{preview.alphabet_coverage.unique_chars}
            </span>
          </div>

          {preview.alphabet_coverage.rare_chars.length > 0 && (
            <div className="coverage-subblock">
              <span className="coverage-label">{t.trainRareChars}</span>
              <div className="char-chip-row">
                {preview.alphabet_coverage.rare_chars.slice(0, 24).map((item) => (
                  <span
                    key={item.codepoint}
                    className="char-chip char-chip-rare archival-text"
                    title={item.codepoint}
                  >
                    {item.char} <small className="mono-num">×{item.count}</small>
                  </span>
                ))}
              </div>
            </div>
          )}

          {preview.alphabet_coverage.missing_profile_chars.length > 0 && (
            <div className="coverage-subblock">
              <span className="coverage-label">{t.trainMissingProfile}</span>
              <div className="char-chip-row">
                {preview.alphabet_coverage.missing_profile_chars.map((item) => (
                  <span
                    key={item.codepoint}
                    className="char-chip char-chip-missing archival-text"
                    title={item.codepoint}
                  >
                    {item.char} <small className="mono-num">×0</small>
                  </span>
                ))}
              </div>
            </div>
          )}

          {preview.alphabet_coverage.rare_chars.length === 0 &&
            preview.alphabet_coverage.missing_profile_chars.length === 0 && (
              <div className="coverage-ok-note">
                <CheckCircle2 size={14} />
                <span>{t.trainCoverageOk}</span>
              </div>
            )}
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
  fontPreset: FontPreset;
  powerMode: PowerMode;
  busy: boolean;
  onChangeFontPreset: (preset: FontPreset) => void;
  onChangePowerMode: (mode: PowerMode) => void;
  onSaveProject: (payload: {
    name: string;
    script_profile: ScriptProfile;
    raise_top_px: number;
    auto_raise_top: boolean;
  }) => Promise<void>;
  onReindex: () => Promise<void>;
  onUploadModel: (files: FileList, scope: "shared" | "project") => Promise<boolean>;
  onClose: () => void;
}

function formatOnnxProviders(providers: string[]): string[] {
  return providers
    .map((p) => p.replace(/ExecutionProvider$/, ""))
    .filter((p) => p && p !== "Azure");
}

export function SettingsDrawer({
  t,
  project,
  engines,
  fontPreset,
  powerMode,
  busy,
  onChangeFontPreset,
  onChangePowerMode,
  onSaveProject,
  onReindex,
  onUploadModel,
  onClose,
}: SettingsDrawerProps) {
  const [name, setName] = useState(project?.manifest.name ?? "");
  const [profile, setProfile] = useState<ScriptProfile>(
    (project?.manifest.script_profile as ScriptProfile) || "cu-synodal"
  );
  const [raiseTop, setRaiseTop] = useState(project?.manifest.raise_top_px ?? 52);
  const [autoRaiseTop, setAutoRaiseTop] = useState(project?.manifest.auto_raise_top ?? true);
  const [modelFiles, setModelFiles] = useState<FileList | null>(null);
  const [modelScope, setModelScope] = useState<"shared" | "project">("shared");
  const [modelInputKey, setModelInputKey] = useState(0);

  useEffect(() => {
    if (project) {
      setName(project.manifest.name);
      setProfile((project.manifest.script_profile as ScriptProfile) || "cu-synodal");
      setRaiseTop(project.manifest.raise_top_px);
      setAutoRaiseTop(project.manifest.auto_raise_top ?? true);
    }
  }, [project]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest('[data-typolith-portal="true"]')) return;
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const profileOptions = useMemo<Array<SelectOption<ScriptProfile>>>(
    () => [
      { value: "cu-synodal", label: "cu-synodal", description: t.profileCuDesc },
      { value: "pre-1918", label: "pre-1918", description: t.profilePre1918Desc },
      { value: "belarusian-hist", label: "belarusian-hist", description: t.profileBelDesc },
      { value: "polytonic", label: "polytonic", description: t.profilePolyDesc },
    ],
    [t]
  );

  const fontOptions = useMemo<Array<SelectOption<FontPreset>>>(
    () => [
      { value: "auto", label: t.fontPresetAuto },
      { value: "academic", label: t.fontPresetAcademic },
      { value: "slavonic", label: t.fontPresetSlavonic },
      { value: "sans", label: t.fontPresetSans },
      { value: "mono", label: t.fontPresetMono },
    ],
    [t]
  );

  const scopeOptions = useMemo<Array<SelectOption<"shared" | "project">>>(
    () => [
      { value: "shared", label: t.modelScopeShared },
      { value: "project", label: t.modelScopeProject },
    ],
    [t]
  );

  const onnxProviders = engines?.optical.onnxruntime
    ? formatOnnxProviders(engines.optical.onnx_providers)
    : [];

  return (
    <div className="drawer-backdrop" onMouseDown={onClose}>
      <aside className="settings-drawer" onMouseDown={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h2>{t.settingsTitleFull}</h2>
            <p className="modal-sub">{t.settingsSubtitle}</p>
          </div>
          <button type="button" className="tb-icon-btn" onClick={onClose} aria-label={t.modalClose}>
            <X size={17} />
          </button>
        </div>

        <div className="drawer-body">
          {/* Section 1: Project & Display */}
          <section className="settings-card">
            <div className="settings-card-head">
              <BookType size={16} />
              <h3>{t.settingsSectionProject}</h3>
            </div>

            <label className="field">
              <span>{t.projectName}</span>
              <input type="text" value={name} onChange={(e) => setName(e.target.value)} />
            </label>

            <div className="field">
              <span>{t.scriptProfile}</span>
              <CustomSelect
                value={profile}
                options={profileOptions}
                onChange={setProfile}
                ariaLabel={t.scriptProfile}
              />
            </div>

            <div className="field">
              <span>{t.transcriptionFont}</span>
              <CustomSelect
                value={fontPreset}
                options={fontOptions}
                onChange={onChangeFontPreset}
                ariaLabel={t.transcriptionFont}
              />
            </div>
          </section>

          {/* Section 2: Line Layout */}
          <section className="settings-card">
            <div className="settings-card-head">
              <SlidersHorizontal size={16} />
              <h3>{t.settingsSectionLayout}</h3>
            </div>

            <div className="field">
              <div className="field-label-row">
                <span>{t.raiseTopSetting}</span>
                <span className="value-pill mono-num">{raiseTop} px</span>
              </div>
              <input
                type="range"
                className="styled-range"
                min={0}
                max={120}
                value={raiseTop}
                onChange={(e) => setRaiseTop(Number(e.target.value))}
              />
              <small className="field-help">{t.raiseTopHelp}</small>
            </div>

            <label className="checkbox-field" title={t.autoRaiseTopHelp}>
              <input
                type="checkbox"
                checked={autoRaiseTop}
                onChange={(e) => setAutoRaiseTop(e.target.checked)}
              />
              <span>{t.autoRaiseTopLabel}</span>
            </label>

            <div className="settings-card-footer">
              <button
                type="button"
                className="btn-primary"
                disabled={busy || !name.trim()}
                onClick={() =>
                  void onSaveProject({
                    name: name.trim(),
                    script_profile: profile,
                    raise_top_px: raiseTop,
                    auto_raise_top: autoRaiseTop,
                  })
                }
              >
                {t.saveSettings}
              </button>
            </div>
          </section>

          {/* Section 3: Recognition Models */}
          <section className="settings-card">
            <div className="settings-card-head">
              <Layers size={16} />
              <h3>{t.settingsSectionModels}</h3>
            </div>

            {engines && engines.local_models.length > 0 ? (
              <div className="models-list">
                {engines.local_models.map((m) => {
                  const filename = m.split("/").pop() ?? m;
                  const ext = filename.includes(".") ? filename.split(".").pop()?.toUpperCase() : "MODEL";
                  return (
                    <div key={m} className="model-item">
                      <Cpu size={15} className="model-item-icon" />
                      <span className="model-item-name mono-num">{filename}</span>
                      <span className="model-format-pill mono-num">{ext}</span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="field-help">{t.noLocalModels}</p>
            )}

            <div className="model-upload-box">
              <p className="model-upload-hint">{t.modelUploadHint}</p>
              <label className="tb-btn file-picker-label">
                <FolderUp size={15} />
                <span>{t.modelChooseFiles}</span>
                <input
                  key={modelInputKey}
                  type="file"
                  multiple
                  accept=".onnx,.json,.safetensors,.mlmodel,.zip"
                  onChange={(e) => setModelFiles(e.target.files)}
                  hidden
                />
              </label>
              {modelFiles && modelFiles.length > 0 && (
                <div className="model-upload-files">
                  {Array.from(modelFiles).map((f) => (
                    <span key={f.name} className="file-chip mono-num">
                      {f.name}
                    </span>
                  ))}
                </div>
              )}
              <div className="field">
                <span>{t.modelScopeLabel}</span>
                <CustomSelect
                  value={modelScope}
                  options={scopeOptions}
                  onChange={setModelScope}
                  ariaLabel={t.modelScopeLabel}
                />
              </div>
              <button
                type="button"
                className="btn-primary"
                disabled={busy || !modelFiles || modelFiles.length === 0}
                onClick={async () => {
                  if (!modelFiles) return;
                  const ok = await onUploadModel(modelFiles, modelScope);
                  if (ok) {
                    setModelFiles(null);
                    setModelInputKey((k) => k + 1);
                  }
                }}
              >
                <UploadCloud size={15} />
                <span>{t.modelUploadRun}</span>
              </button>
            </div>

            {engines?.registry.models.map((entry) => (
              <div key={entry.id} className="registry-entry">
                <div className="registry-entry-top">
                  <strong>{entry.title}</strong>
                  <span className="registry-badge mono-num">
                    {entry.script_profile} · {entry.raise_top_px}px
                  </span>
                </div>
                {entry.notes && <small className="field-help">{entry.notes}</small>}
              </div>
            ))}

            <details className="code-hint-details">
              <summary>{t.onnxHintSummary}</summary>
              <code className="code-hint">{t.onnxHint}</code>
            </details>
          </section>

          {/* Section 4: Engines & Maintenance */}
          <section className="settings-card">
            <div className="settings-card-head">
              <Wrench size={16} />
              <h3>{t.settingsSectionEngines}</h3>
            </div>

            <div className="field power-mode-field">
              <span>{t.powerModeLabel}</span>
              <div className="segmented-control power-mode-seg" role="radiogroup" aria-label={t.powerModeLabel}>
                {(
                  [
                    { value: "quiet", label: t.powerModeQuiet, tip: t.powerModeQuietTip },
                    { value: "normal", label: t.powerModeNormal, tip: t.powerModeNormalTip },
                    { value: "max", label: t.powerModeMax, tip: t.powerModeMaxTip },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    role="radio"
                    aria-checked={powerMode === opt.value}
                    className={`seg-btn ${powerMode === opt.value ? "active" : ""}`}
                    title={opt.tip}
                    onClick={() => onChangePowerMode(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <small className="field-help">
                {powerMode === "quiet"
                  ? t.powerModeQuietTip
                  : powerMode === "max"
                    ? t.powerModeMaxTip
                    : t.powerModeNormalTip}
              </small>
            </div>

            <div className="modal-divider" />

            {engines && (
              <div className="engines-list">
                <div className="engine-row">
                  <span className="engine-name">Layout: Projection</span>
                  <span className="pill-ok">Ready</span>
                </div>
                <div className="engine-row">
                  <span className="engine-name">Layout: Kraken blla</span>
                  <span className={engines.layout.blla ? "pill-ok" : "pill-muted"}>
                    {engines.layout.blla ? "Ready" : t.notInstalled}
                  </span>
                </div>
                <div className="engine-row">
                  <span className="engine-name">Optical: ONNX Runtime</span>
                  {onnxProviders.length > 0 ? (
                    <div className="provider-chips">
                      {onnxProviders.map((prov) => (
                        <span key={prov} className="provider-chip mono-num">
                          {prov}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <span className="pill-muted">{t.notInstalled}</span>
                  )}
                </div>
                <div className="engine-row">
                  <span className="engine-name">Optical: Kraken</span>
                  <span className={engines.optical.kraken ? "pill-ok" : "pill-muted"}>
                    {engines.optical.kraken ? "Ready" : t.notInstalled}
                  </span>
                </div>
              </div>
            )}

            <div className="modal-divider" />

            <div className="maintenance-block">
              <button type="button" className="tb-btn" disabled={busy} onClick={() => void onReindex()}>
                <RefreshCw size={15} />
                <span>{t.reindexBtn}</span>
              </button>
              <small className="field-help">{t.reindexHelp}</small>
            </div>
          </section>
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

/* ---------------- QA Diagnostics Modal ---------------- */

interface QaModalProps {
  t: Messages;
  onJumpIssue: (pageId: string, lineId: string | null) => void;
  onClose: () => void;
}

export function QaModal({ t, onJumpIssue, onClose }: QaModalProps) {
  const [report, setReport] = useState<QaReport | null>(null);
  const [kindFilter, setKindFilter] = useState<QaIssueKind | "all">("all");
  const [loading, setLoading] = useState(false);

  async function runScan() {
    setLoading(true);
    try {
      const res = await fetch(apiUrl("/api/project/qa?max_issues=300"));
      if (res.ok) {
        const data = (await res.json()) as QaReport;
        setReport(data);
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void runScan();
  }, []);

  const kindLabel = (kind: QaIssueKind): string => {
    switch (kind) {
      case "latin_homoglyph":
        return t.qaKindHomoglyph;
      case "dangling_combining":
        return t.qaKindCombining;
      case "empty_line":
        return t.qaKindEmpty;
      case "stub_line":
        return t.qaKindStub;
      case "unsegmented_page":
        return t.qaKindUnsegmented;
    }
  };

  const visibleIssues =
    report?.issues.filter((item) => kindFilter === "all" || item.kind === kindFilter) ?? [];

  const kindsOrder: QaIssueKind[] = [
    "latin_homoglyph",
    "dangling_combining",
    "unsegmented_page",
    "empty_line",
    "stub_line",
  ];

  return (
    <ModalFrame title={t.qaModalTitle} subtitle={t.qaModalSub} onClose={onClose} wide>
      {report && (
        <>
          <div className="qa-summary-bar">
            <span className="mono-num muted">
              {t.qaScannedMeta}: {report.summary.pages_scanned} {t.pagesCount} ·{" "}
              {report.summary.lines_scanned} {t.linesCount}
            </span>
            <strong className="mono-num">
              {report.summary.total} {t.flaggedCount}
            </strong>
          </div>

          {report.summary.total === 0 ? (
            <div className="coverage-ok-note">
              <ShieldCheck size={16} />
              <span>{t.qaNoIssues}</span>
            </div>
          ) : (
            <>
              <div className="qa-filter-row">
                <button
                  type="button"
                  className={kindFilter === "all" ? "filter-pill active" : "filter-pill"}
                  onClick={() => setKindFilter("all")}
                >
                  {t.qaAllKinds} ({report.summary.total})
                </button>
                {kindsOrder.map((k) => {
                  const cnt = report.summary.by_kind[k] ?? 0;
                  if (cnt === 0) return null;
                  return (
                    <button
                      key={k}
                      type="button"
                      className={kindFilter === k ? "filter-pill active" : "filter-pill"}
                      onClick={() => setKindFilter(k)}
                    >
                      {kindLabel(k)} ({cnt})
                    </button>
                  );
                })}
              </div>

              <div className="qa-list">
                {visibleIssues.map((issue, idx) => (
                  <button
                    key={`${issue.page_id}-${issue.line_id ?? "page"}-${issue.kind}-${idx}`}
                    type="button"
                    className="qa-row"
                    onClick={() => {
                      onJumpIssue(issue.page_id, issue.line_id);
                      onClose();
                    }}
                  >
                    <div className="qa-row-top">
                      <span className={`qa-severity-dot qa-severity-${issue.severity}`} />
                      <span className="mono-num qa-loc">
                        {issue.page_id}
                        {issue.line_id ? ` · ${issue.line_id}` : ""}
                      </span>
                      <span className="qa-kind-tag">{kindLabel(issue.kind)}</span>
                      <span className="qa-detail">{issue.detail}</span>
                    </div>
                    {issue.text && <div className="qa-snippet archival-text">{issue.text}</div>}
                  </button>
                ))}
                {report.truncated > 0 && (
                  <div className="muted mono-num">
                    {t.replaceTruncatedNote} {report.truncated}
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={() => void runScan()} disabled={loading}>
          <RefreshCw size={14} />
          <span>{t.qaRescanBtn}</span>
        </button>
        <button type="button" className="btn-primary" onClick={onClose}>
          <span>{t.modalClose}</span>
        </button>
      </div>
    </ModalFrame>
  );
}
