import { CheckCircle2, ChevronDown, Layers, Loader2, Settings2 } from "lucide-react";
import { useMemo, useState } from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  BatchProcessResult,
  BatchScope,
  BatchSteps,
  ComputeDevice,
  EnginesInfo,
  LangCode,
  LayoutBackend,
  PowerMode,
  RecognitionMode,
  RestoreScanMode,
  ReviewStrictness,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { ModalFrame } from "./Modals";

interface BatchModalProps {
  t: Messages;
  lang: LangCode;
  engines: EnginesInfo | null;
  totalPages: number;
  selectedPageIds: string[];
  defaultLayoutBackend: LayoutBackend;
  defaultLayoutModel: string;
  defaultDevice: ComputeDevice;
  defaultModel: string;
  defaultPowerMode: PowerMode;
  defaultRecognitionMode: RecognitionMode;
  defaultRestoreScan: RestoreScanMode;
  defaultReviewStrictness: ReviewStrictness;
  defaultAutoRouteScripts?: boolean;
  onAfterRun: () => Promise<void>;
  onClose: () => void;
}

export function BatchModal({
  t,
  lang,
  engines,
  totalPages,
  selectedPageIds,
  defaultLayoutBackend,
  defaultLayoutModel,
  defaultDevice,
  defaultModel,
  defaultPowerMode,
  defaultRecognitionMode,
  defaultRestoreScan,
  defaultReviewStrictness,
  defaultAutoRouteScripts = false,
  onAfterRun,
  onClose,
}: BatchModalProps) {
  const [scope, setScope] = useState<BatchScope>(
    selectedPageIds.length > 0 ? "selected" : "unverified"
  );
  const [pageRange, setPageRange] = useState("");
  const [steps, setSteps] = useState<BatchSteps>(
    defaultModel ? "segment_and_ocr" : "segment_only"
  );
  const [layoutBackend, setLayoutBackend] = useState<LayoutBackend>(defaultLayoutBackend);
  const [layoutModelPath, setLayoutModelPath] = useState<string>(defaultLayoutModel);
  const [device, setDevice] = useState<ComputeDevice>(defaultDevice);
  const [modelPath, setModelPath] = useState<string>(defaultModel);
  const [powerMode, setPowerMode] = useState<PowerMode>(defaultPowerMode);
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>(defaultRecognitionMode);
  const [restoreScan, setRestoreScan] = useState<RestoreScanMode>(defaultRestoreScan);
  const [reviewStrictness, setReviewStrictness] =
    useState<ReviewStrictness>(defaultReviewStrictness);
  const [twoPass, setTwoPass] = useState(totalPages > 1);
  const [autoRouteScripts, setAutoRouteScripts] = useState(defaultAutoRouteScripts);
  const [overwriteVerified, setOverwriteVerified] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [running, setRunning] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [result, setResult] = useState<BatchProcessResult | null>(null);

  const scopeOptions = useMemo<Array<SelectOption<BatchScope>>>(() => {
    const opts: Array<SelectOption<BatchScope>> = [
      { value: "unverified", label: t.batchScopeUnverified },
      { value: "all", label: `${t.batchScopeAll} (${totalPages})` },
    ];
    if (selectedPageIds.length > 0) {
      opts.push({
        value: "selected",
        label: `${t.batchScopeSelected} (${selectedPageIds.length})`,
      });
    }
    opts.push({ value: "range", label: t.batchScopeRange });
    return opts;
  }, [t, totalPages, selectedPageIds.length]);

  const stepOptions = useMemo<Array<SelectOption<BatchSteps>>>(
    () => [
      { value: "segment_and_ocr", label: t.batchStepsBoth },
      { value: "segment_only", label: t.batchStepsSegOnly },
      { value: "ocr_only", label: t.batchStepsOcrOnly },
    ],
    [t]
  );

  const layoutOptions = useMemo<Array<SelectOption<LayoutBackend>>>(
    () => [
      { value: "auto", label: t.engineAuto },
      {
        value: "onnx-layout",
        label: t.engineOnnxLayout,
        badge: engines?.layout["onnx-layout"] ? undefined : t.notInstalled,
        disabled: !engines?.layout["onnx-layout"],
      },
      {
        value: "eynollah",
        label: t.engineEynollah,
        badge: engines?.layout.eynollah ? undefined : t.notInstalled,
        disabled: !engines?.layout.eynollah,
      },
      { value: "projection", label: t.engineProjection },
      {
        value: "blla",
        label: t.engineBlla,
        badge: engines?.layout.blla ? undefined : t.notInstalled,
        disabled: !engines?.layout.blla,
      },
    ],
    [t, engines?.layout]
  );

  const layoutModelOptions = useMemo<Array<SelectOption<string>>>(() => {
    const models = engines?.layout_models ?? [];
    return [
      { value: "", label: t.layoutModelDefault },
      ...models.map((m) => ({
        value: m.path,
        label: m.name,
        description: m.source,
      })),
    ];
  }, [engines?.layout_models, t.layoutModelDefault]);

  const gpuDevice: ComputeDevice =
    engines?.hardware?.torch_mps_available && !engines?.hardware?.torch_cuda_available
      ? "mps"
      : "cuda";

  const deviceOptions = useMemo<Array<SelectOption<ComputeDevice>>>(
    () => [
      { value: "auto", label: t.deviceAuto },
      { value: gpuDevice, label: t.deviceGpu },
      { value: "cpu", label: t.deviceCpu },
    ],
    [t, gpuDevice]
  );

  const modelOptions = useMemo<Array<SelectOption<string>>>(() => {
    const entries = engines?.registry.models ?? [];
    return (engines?.local_models ?? []).map((m) => {
      const fname = m.split("/").pop() ?? m;
      const match = entries.find((e) => e.installed_path === m);
      if (match) {
        const title = lang === "ru" ? match.title_ru || match.title : match.title;
        return { value: m, label: title, description: fname };
      }
      return { value: m, label: fname };
    });
  }, [engines?.local_models, engines?.registry.models, lang]);

  const powerOptions = useMemo<Array<SelectOption<PowerMode>>>(
    () => [
      { value: "quiet", label: t.powerModeQuiet },
      { value: "normal", label: t.powerModeNormal },
      { value: "max", label: t.powerModeMax },
    ],
    [t]
  );

  const restoreOptions = useMemo<Array<SelectOption<RestoreScanMode>>>(
    () => [
      { value: "off", label: t.restoreScanOff },
      { value: "auto", label: t.restoreScanAuto },
      { value: "restore", label: t.restoreScanRestore },
      {
        value: "neural",
        label: t.restoreScanNeural,
        badge: engines && !engines.restore_model_available ? t.notInstalled : undefined,
      },
    ],
    [t, engines]
  );

  const strictnessOptions = useMemo<Array<SelectOption<ReviewStrictness>>>(
    () => [
      { value: "strict", label: t.reviewStrictnessStrict },
      { value: "standard", label: t.reviewStrictnessStandard },
      { value: "fast", label: t.reviewStrictnessFast },
    ],
    [t]
  );

  const needsOcr = steps === "segment_and_ocr" || steps === "ocr_only";
  const needsLayout = steps === "segment_and_ocr" || steps === "segment_only";

  async function handleRun() {
    setErrMsg(null);
    if (needsOcr && !modelPath) {
      setErrMsg(t.batchNeedModel);
      return;
    }
    if (scope === "range" && !pageRange.trim()) {
      setErrMsg(t.batchNeedRange);
      return;
    }
    setRunning(true);
    try {
      const res = await fetch(apiUrl("/api/project/batch-process"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scope,
          page_ids: scope === "selected" ? selectedPageIds : undefined,
          page_range: scope === "range" ? pageRange.trim() : undefined,
          steps,
          layout_backend: layoutBackend,
          layout_model_path: needsLayout && layoutModelPath ? layoutModelPath : null,
          device,
          overwrite_verified: overwriteVerified,
          model_path: needsOcr ? modelPath : null,
          restore_scan: restoreScan,
          review_strictness: needsOcr ? reviewStrictness : undefined,
          power_mode: powerMode,
          recognition_mode: needsOcr ? recognitionMode : undefined,
          detect_styles: true,
          two_pass: needsOcr ? twoPass : false,
          auto_route_scripts: needsOcr ? autoRouteScripts : false,
        }),
      });
      if (!res.ok) {
        throw await extractApiError(res, lang, "recognize");
      }
      const data = (await res.json()) as BatchProcessResult;
      setResult(data);
      await onAfterRun();
    } catch (err) {
      setErrMsg(formatUserError(err, lang, "recognize"));
    } finally {
      setRunning(false);
    }
  }

  return (
    <ModalFrame
      title={t.batchTitle}
      subtitle={t.batchSubtitle}
      closeLabel={t.modalClose}
      onClose={onClose}
      wide
    >
      <div className="form-grid-2">
        <label className="field">
          <span>{t.batchScopeLabel}</span>
          <CustomSelect
            size="md"
            value={scope}
            options={scopeOptions}
            onChange={setScope}
            ariaLabel={t.batchScopeLabel}
          />
        </label>

        <label className="field">
          <span>{t.batchStepsLabel}</span>
          <CustomSelect
            size="md"
            value={steps}
            options={stepOptions}
            onChange={setSteps}
            ariaLabel={t.batchStepsLabel}
          />
        </label>
      </div>

      {scope === "range" && (
        <label className="field">
          <span>{t.batchScopeRange}</span>
          <input
            type="text"
            value={pageRange}
            placeholder={t.batchRangePlaceholder}
            onChange={(e) => setPageRange(e.target.value)}
          />
        </label>
      )}

      {needsOcr && (
        <>
          <label className="field">
            <span>{t.batchModelLabel}</span>
            {modelOptions.length > 0 ? (
              <CustomSelect
                size="md"
                value={modelPath}
                options={modelOptions}
                onChange={setModelPath}
                ariaLabel={t.batchModelLabel}
              />
            ) : (
              <div className="selected-files-note">{t.noLocalModels}</div>
            )}
          </label>

          <div className="field">
            <span>{t.recognitionModeLabel}</span>
            <div
              className="segmented-control power-mode-seg"
              role="radiogroup"
              aria-label={t.recognitionModeLabel}
            >
              {(
                [
                  { value: "fast", label: t.recognitionModeFast, tip: t.recognitionModeFastTip },
                  { value: "quality", label: t.recognitionModeQuality, tip: t.recognitionModeQualityTip },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  role="radio"
                  aria-checked={recognitionMode === opt.value}
                  className={`seg-btn ${recognitionMode === opt.value ? "active" : ""}`}
                  data-tooltip={opt.tip}
                  onClick={() => setRecognitionMode(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      <button
        type="button"
        className="collapsible-adv-btn"
        aria-expanded={showAdvanced}
        onClick={() => setShowAdvanced((v) => !v)}
      >
        <span className="collapsible-adv-title">
          <Settings2 size={13} />
          <span>{t.advancedSettingsBtn}</span>
        </span>
        <ChevronDown
          size={13}
          style={{
            transform: showAdvanced ? "rotate(180deg)" : undefined,
            transition: "transform 140ms ease",
          }}
        />
      </button>

      <div
        className={showAdvanced ? "smooth-collapse is-open" : "smooth-collapse"}
        aria-hidden={!showAdvanced}
        inert={!showAdvanced ? true : undefined}
      >
        <div className="smooth-collapse-inner">
          <div className="collapsible-adv-body">
            {needsOcr && totalPages > 1 && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={twoPass}
                  onChange={(e) => setTwoPass(e.target.checked)}
                />
                <span>{t.batchTwoPassLabel}</span>
              </label>
            )}

            {needsLayout ? (
              <div className="form-grid-2">
                <label className="field">
                  <span>{t.segmentEngineLabel}</span>
                  <CustomSelect
                    size="md"
                    value={layoutBackend}
                    options={layoutOptions}
                    onChange={setLayoutBackend}
                    ariaLabel={t.segmentEngineLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.computeDeviceLabel}</span>
                  <CustomSelect
                    size="md"
                    value={device}
                    options={deviceOptions}
                    onChange={setDevice}
                    ariaLabel={t.computeDeviceLabel}
                  />
                </label>
              </div>
            ) : (
              <label className="field">
                <span>{t.computeDeviceLabel}</span>
                <CustomSelect
                  size="md"
                  value={device}
                  options={deviceOptions}
                  onChange={setDevice}
                  ariaLabel={t.computeDeviceLabel}
                />
              </label>
            )}

            {needsLayout &&
              (engines?.layout_models?.length ?? 0) > 0 &&
              (layoutBackend === "auto" || layoutBackend === "onnx-layout") && (
                <label className="field">
                  <span>{t.layoutModelLabel}</span>
                  <CustomSelect
                    size="md"
                    value={layoutModelPath}
                    options={layoutModelOptions}
                    onChange={setLayoutModelPath}
                    ariaLabel={t.layoutModelLabel}
                  />
                </label>
              )}

            {needsOcr && (
              <div className="form-grid-2">
                <label className="field">
                  <span>{t.powerModeShortLabel}</span>
                  <CustomSelect
                    size="md"
                    value={powerMode}
                    options={powerOptions}
                    onChange={setPowerMode}
                    ariaLabel={t.powerModeShortLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.restoreScanLabel}</span>
                  <CustomSelect
                    size="md"
                    value={restoreScan}
                    options={restoreOptions}
                    onChange={setRestoreScan}
                    ariaLabel={t.restoreScanLabel}
                  />
                </label>

                <label className="field">
                  <span>{t.reviewStrictnessLabel}</span>
                  <CustomSelect
                    size="md"
                    value={reviewStrictness}
                    options={strictnessOptions}
                    onChange={setReviewStrictness}
                    ariaLabel={t.reviewStrictnessLabel}
                  />
                </label>
              </div>
            )}

            {needsLayout && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={overwriteVerified}
                  onChange={(e) => setOverwriteVerified(e.target.checked)}
                />
                <span>{t.batchOverwriteVerified}</span>
              </label>
            )}

            {needsOcr && engines?.style_model_available && (engines?.local_models?.length ?? 0) >= 2 && (
              <label className="checkbox-field">
                <input
                  type="checkbox"
                  checked={autoRouteScripts}
                  onChange={(e) => setAutoRouteScripts(e.target.checked)}
                />
                <span>{t.batchAutoRouteScripts}</span>
              </label>
            )}
          </div>
        </div>
      </div>

      {errMsg && <div className="selected-files-note" style={{ color: "var(--color-danger, #c62828)" }}>{errMsg}</div>}

      {result && (
        <div className="selected-files-note mono-num" style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <CheckCircle2 size={16} />
          <span>
            {t.batchDoneSummary} {result.processed} ({result.total_lines} {t.batchLinesLabel})
          </span>
          {result.skipped_verified.length > 0 && (
            <span>· {t.batchSkippedVerified} {result.skipped_verified.length}</span>
          )}
          {result.skipped_empty.length > 0 && (
            <span>· {t.batchSkippedEmpty} {result.skipped_empty.length}</span>
          )}
          {result.styles_updated_lines > 0 && (
            <span>· {t.batchStylesUpdated} {result.styles_updated_lines}</span>
          )}
          {result.routing?.enabled && Object.keys(result.routing.routed_by_script ?? {}).length > 0 && (
            <span>
              · {t.autoRouteShort}:{" "}
              {Object.entries(result.routing.routed_by_script)
                .filter(([, cnt]) => cnt > 0)
                .map(([sc, cnt]) => `${sc}: ${cnt}`)
                .join(", ")}
            </span>
          )}
          {result.two_pass && (
            <span>
              · {t.batchTwoPassSummary} {result.two_pass.lines_resolved}/{result.two_pass.pass2_lines_refined} (
              {Math.max(0, result.two_pass.pass1_pages - result.two_pass.pass2_pages_touched)}{" "}
              {t.batchTwoPassSkippedPages})
            </span>
          )}
          <span>· {result.elapsed_sec} {t.batchElapsedSec}</span>
        </div>
      )}

      <div className="modal-actions-row">
        <button type="button" className="tb-btn" onClick={onClose} disabled={running}>
          {t.modalClose}
        </button>
        <button
          type="button"
          className="btn-primary"
          disabled={running || totalPages === 0 || (needsOcr && !modelPath)}
          onClick={() => void handleRun()}
        >
          {running ? <Loader2 size={16} className="spin" /> : <Layers size={16} />}
          <span>{running ? t.batchRunningBtn : t.batchRunBtn}</span>
        </button>
      </div>
    </ModalFrame>
  );
}
