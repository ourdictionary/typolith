import { useVirtualizer } from "@tanstack/react-virtual";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LineStripEditor } from "./components/LineStripEditor";
import { PageCanvas } from "./components/PageCanvas";
import { VirtualizedLineList } from "./components/VirtualizedLineList";
import { createUndoRedoStack, popRedo, popUndo, pushCommand } from "./history";
import { apiUrl } from "./platform";
import type {
  EnginesInfo,
  ExportFormat,
  LayoutBackend,
  LineStatus,
  Page,
  PageSummary,
  ProjectInfo,
  RecognizeResponse,
  SearchHit,
  SegmentResponse,
  TextLine,
  VerifyResponse,
} from "./types";

function isEditableFocus(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.closest(".cm-editor")) return true;
  return target.isContentEditable;
}

export default function App() {
  const [project, setProject] = useState<ProjectInfo | null>(null);
  const [engines, setEngines] = useState<EnginesInfo | null>(null);
  const [pages, setPages] = useState<PageSummary[]>([]);
  const [activePageId, setActivePageId] = useState<string | null>(null);
  const [activePage, setActivePage] = useState<Page | null>(null);
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null);
  const [layoutBackend, setLayoutBackend] = useState<LayoutBackend>("auto");
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [onlyFlagged, setOnlyFlagged] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [historyStack, setHistoryStack] = useState(() => createUndoRedoStack());
  const [error, setError] = useState<string | null>(null);
  const [vlmOpen, setVlmOpen] = useState(false);
  const [vlmBaseUrl, setVlmBaseUrl] = useState("http://127.0.0.1:8000/v1");
  const [vlmModel, setVlmModel] = useState("Qwen/Qwen3-VL-8B-Instruct");
  const [vlmThreshold, setVlmThreshold] = useState("0.85");
  const [exportFormat, setExportFormat] = useState<ExportFormat>("pdf");

  const sidebarScrollRef = useRef<HTMLDivElement | null>(null);

  const pageVirtualizer = useVirtualizer({
    count: pages.length,
    getScrollElement: () => sidebarScrollRef.current,
    estimateSize: () => 56,
    overscan: 8,
  });

  const loadOverview = useCallback(async () => {
    try {
      const [projRes, pagesRes, engRes] = await Promise.all([
        fetch(apiUrl("/api/project")),
        fetch(apiUrl("/api/pages")),
        fetch(apiUrl("/api/engines")),
      ]);
      if (!projRes.ok || !pagesRes.ok) {
        throw new Error("Не удалось загрузить проект Typolith");
      }
      const projData = (await projRes.json()) as ProjectInfo;
      const pagesData = (await pagesRes.json()) as PageSummary[];
      setProject(projData);
      setPages(pagesData);
      setActivePageId((prev) => prev ?? (pagesData[0]?.id ?? null));
      if (engRes.ok) {
        const engData = (await engRes.json()) as EnginesInfo;
        setEngines(engData);
        setSelectedModel((prev) => prev || engData.local_models[0] || "");
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (!activePageId) {
      setActivePage(null);
      return;
    }
    fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`))
      .then((res) => res.json())
      .then((page: Page) => {
        setActivePage(page);
        const allLines = page.regions.flatMap((r) => r.lines);
        setSelectedLineId((prev) => (allLines.some((l) => l.id === prev) ? prev : allLines[0]?.id ?? null));
      })
      .catch(() => setActivePage(null));
  }, [activePageId]);

  useEffect(() => {
    if (!query.trim()) {
      setSearchHits([]);
      return;
    }
    const timer = window.setTimeout(() => {
      fetch(apiUrl(`/api/search?q=${encodeURIComponent(query)}&limit=50`))
        .then((res) => res.json())
        .then((data: { items: SearchHit[] }) => setSearchHits(data.items))
        .catch(() => setSearchHits([]));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [query]);

  const pageLines: TextLine[] = useMemo(
    () => (activePage ? activePage.regions.flatMap((r) => r.lines) : []),
    [activePage]
  );

  const selectedLine = useMemo(
    () => pageLines.find((l) => l.id === selectedLineId) ?? null,
    [pageLines, selectedLineId]
  );

  const handleNextFlagged = useCallback(async () => {
    const params = new URLSearchParams();
    if (activePageId) params.set("after_page_id", activePageId);
    if (selectedLineId) params.set("after_line_id", selectedLineId);
    const res = await fetch(apiUrl(`/api/next-flagged?${params.toString()}`));
    if (!res.ok) return;
    const data = (await res.json()) as { item: SearchHit | null };
    if (data.item) {
      setActivePageId(data.item.page_id);
      setSelectedLineId(data.item.line_id);
    }
  }, [activePageId, selectedLineId]);

  const applyLineUpdate = useCallback(
    async (pageId: string, lineId: string, text: string, status: LineStatus) => {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(pageId)}/lines/${encodeURIComponent(lineId)}`),
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, status }),
        }
      );
      if (!res.ok) {
        throw new Error(`Ошибка сохранения строки ${lineId}`);
      }
      await loadOverview();
      const updatedPage = (await fetch(apiUrl(`/api/pages/${encodeURIComponent(pageId)}`)).then((r) =>
        r.json()
      )) as Page;
      setActivePage(updatedPage);
      setActivePageId(pageId);
      setSelectedLineId(lineId);
    },
    [loadOverview]
  );

  const handleSaveLine = useCallback(
    async (lineId: string, text: string, status: LineStatus) => {
      if (!activePageId) return;
      const existing = pageLines.find((l) => l.id === lineId);
      await applyLineUpdate(activePageId, lineId, text, status);
      if (existing) {
        setHistoryStack((prev) =>
          pushCommand(prev, {
            pageId: activePageId,
            lineId,
            prevText: existing.text,
            prevStatus: existing.status,
            nextText: text,
            nextStatus: status,
          })
        );
      }
    },
    [activePageId, pageLines, applyLineUpdate]
  );

  const handleUndo = useCallback(async () => {
    const { command, stack } = popUndo(historyStack);
    if (!command) return;
    setHistoryStack(stack);
    await applyLineUpdate(command.pageId, command.lineId, command.prevText, command.prevStatus);
    setStatusNotice(`Отменено изменение строки ${command.lineId}`);
  }, [historyStack, applyLineUpdate]);

  const handleRedo = useCallback(async () => {
    const { command, stack } = popRedo(historyStack);
    if (!command) return;
    setHistoryStack(stack);
    await applyLineUpdate(command.pageId, command.lineId, command.nextText, command.nextStatus);
    setStatusNotice(`Повторено изменение строки ${command.lineId}`);
  }, [historyStack, applyLineUpdate]);

  const handleSegmentPage = useCallback(async () => {
    if (!activePageId) return;
    setBusyAction("segment");
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/segment`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ backend: layoutBackend }),
        }
      );
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(body.detail || `Ошибка сегментации (${res.status})`);
      }
      const data = (await res.json()) as SegmentResponse;
      setActivePage(data.page);
      const allLines = data.page.regions.flatMap((r) => r.lines);
      setSelectedLineId(allLines[0]?.id ?? null);
      await loadOverview();
      setStatusNotice(`Сегментация (${data.engine}): найдено строк — ${allLines.length}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  }, [activePageId, layoutBackend, loadOverview]);

  const handleRecognizePage = useCallback(async () => {
    if (!activePageId || !selectedModel) return;
    setBusyAction("ocr");
    setError(null);
    try {
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/recognize`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_path: selectedModel, backend: "auto" }),
        }
      );
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(body.detail || `Ошибка распознавания (${res.status})`);
      }
      const data = (await res.json()) as RecognizeResponse;
      setActivePage(data.page);
      const allLines = data.page.regions.flatMap((r) => r.lines);
      setSelectedLineId((prev) => prev ?? (allLines[0]?.id ?? null));
      await loadOverview();
      setStatusNotice(`Распознавание (${data.engine}): обработано строк — ${allLines.length}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  }, [activePageId, selectedModel, loadOverview]);

  const handleVerifyPage = useCallback(async () => {
    if (!activePageId) return;
    setBusyAction("verify");
    setError(null);
    try {
      const thresh = Number.parseFloat(vlmThreshold);
      const res = await fetch(
        apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/verify`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base_url: vlmBaseUrl,
            model: vlmModel,
            conf_threshold: Number.isFinite(thresh) ? thresh : 0.85,
          }),
        }
      );
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(body.detail || `Ошибка сверки (${res.status})`);
      }
      const data = (await res.json()) as VerifyResponse;
      setActivePage(data.page);
      await loadOverview();
      setStatusNotice(
        `Сверка VLM: отправлено ${data.report.routed}, совпало ${data.report.agreed}, расхождений ${data.report.disagree}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  }, [activePageId, vlmBaseUrl, vlmModel, vlmThreshold, loadOverview]);

  const handleExportDownload = useCallback(async () => {
    setBusyAction("export");
    setError(null);
    try {
      const res = await fetch(apiUrl("/api/export"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: exportFormat }),
      });
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { detail?: string };
        throw new Error(body.detail || `Ошибка экспорта (${res.status})`);
      }
      const blob = await res.blob();
      const disp = res.headers.get("Content-Disposition") ?? "";
      const match = /filename="([^"]+)"/.exec(disp);
      const filename = match?.[1] ?? `typolith_export_${exportFormat}`;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
      setStatusNotice(`Экспорт (${exportFormat}) скачан: ${filename}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(null);
    }
  }, [exportFormat]);

  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "F8") {
        evt.preventDefault();
        void handleNextFlagged();
        return;
      }
      if (evt.key === "Tab" && !evt.shiftKey && !evt.altKey && !evt.ctrlKey && !evt.metaKey) {
        if (!isEditableFocus(document.activeElement)) {
          evt.preventDefault();
          void handleNextFlagged();
        }
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && evt.altKey && evt.key.toLowerCase() === "z") {
        evt.preventDefault();
        if (evt.shiftKey) {
          void handleRedo();
        } else {
          void handleUndo();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleNextFlagged, handleUndo, handleRedo]);

  return (
    <div className="studio-layout">
      <aside className="sidebar">
        <header className="brand">
          <h1>Typolith</h1>
          <p>{project ? project.manifest.name : "Локальная студия OCR"}</p>
          {project && (
            <div className="stats-row">
              <span>стр: {project.stats.pages}</span>
              <span>строк: {project.stats.lines}</span>
              <span>спорных: {project.stats.flagged}</span>
            </div>
          )}
        </header>

        <div className="search-box">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Поиск по строкам (FTS5)..."
          />
        </div>

        {query.trim() ? (
          <ul className="nav-list">
            {searchHits.map((hit) => (
              <li
                key={`${hit.page_id}-${hit.line_id}`}
                onClick={() => {
                  setActivePageId(hit.page_id);
                  setSelectedLineId(hit.line_id);
                }}
              >
                <div className="nav-title">
                  {hit.page_id} · {hit.line_id}
                </div>
                <div className="nav-sub">{hit.text}</div>
              </li>
            ))}
          </ul>
        ) : (
          <div ref={sidebarScrollRef} className="nav-virtual-scroll">
            <div
              style={{
                height: `${pageVirtualizer.getTotalSize()}px`,
                width: "100%",
                position: "relative",
              }}
            >
              {pageVirtualizer.getVirtualItems().map((vRow) => {
                const p = pages[vRow.index];
                return (
                  <div
                    key={p.id}
                    className={p.id === activePageId ? "nav-item active" : "nav-item"}
                    onClick={() => setActivePageId(p.id)}
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      width: "100%",
                      height: `${vRow.size}px`,
                      transform: `translateY(${vRow.start}px)`,
                    }}
                  >
                    <div className="nav-title">
                      {p.id} <span className="nav-meta">({p.line_count} стр.)</span>
                    </div>
                    <div className="nav-sub">
                      спорных: {p.flagged_count} · выверено: {p.verified_count}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </aside>

      <main className="workspace">
        <div className="studio-toolbar">
          <div className="toolbar-group">
            <select
              value={layoutBackend}
              onChange={(e) => setLayoutBackend(e.target.value as LayoutBackend)}
              aria-label="Движок сегментации"
            >
              <option value="auto">Сегментация: авто</option>
              <option value="projection">Projection (встроенный)</option>
              <option value="blla" disabled={!engines?.layout.blla}>
                Kraken blla{engines?.layout.blla ? "" : " (не установлен)"}
              </option>
            </select>
            <button
              type="button"
              className="btn-primary"
              disabled={!activePageId || busyAction !== null}
              onClick={() => void handleSegmentPage()}
            >
              {busyAction === "segment" ? "Сегментация..." : "Сегментировать"}
            </button>

            {engines && engines.local_models.length > 0 && (
              <>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  aria-label="Локальная модель"
                >
                  {engines.local_models.map((m) => (
                    <option key={m} value={m}>
                      {m.split("/").pop() ?? m}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!activePageId || pageLines.length === 0 || busyAction !== null}
                  onClick={() => void handleRecognizePage()}
                >
                  {busyAction === "ocr" ? "Распознавание..." : "Распознать"}
                </button>
              </>
            )}

            <button
              type="button"
              disabled={!activePageId || pageLines.length === 0 || busyAction !== null}
              onClick={() => setVlmOpen((prev) => !prev)}
            >
              Сверка VLM
            </button>

            <select
              value={exportFormat}
              onChange={(e) => setExportFormat(e.target.value as ExportFormat)}
              aria-label="Формат экспорта"
            >
              <option value="pdf">Searchable PDF</option>
              <option value="alto">ALTO 4.x (.zip)</option>
              <option value="docx">DOCX</option>
              <option value="markdown">Markdown</option>
              <option value="pagexml">PAGE XML (.zip)</option>
              <option value="train-bundle">Дообучение (.zip)</option>
            </select>
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void handleExportDownload()}
            >
              {busyAction === "export" ? "Экспорт..." : "Экспорт"}
            </button>
          </div>

          <div className="toolbar-group">
            <button
              type="button"
              disabled={historyStack.past.length === 0}
              onClick={() => void handleUndo()}
              title="Ctrl/Cmd+Alt+Z"
            >
              ↩ Отменить ({historyStack.past.length})
            </button>
            <button
              type="button"
              disabled={historyStack.future.length === 0}
              onClick={() => void handleRedo()}
              title="Ctrl/Cmd+Alt+Shift+Z"
            >
              ↪ Повторить ({historyStack.future.length})
            </button>
          </div>
        </div>

        {vlmOpen && (
          <div className="vlm-bar">
            <label>
              URL{" "}
              <input
                type="text"
                value={vlmBaseUrl}
                onChange={(e) => setVlmBaseUrl(e.target.value)}
                placeholder="http://127.0.0.1:8000/v1"
              />
            </label>
            <label>
              Модель{" "}
              <input
                type="text"
                value={vlmModel}
                onChange={(e) => setVlmModel(e.target.value)}
                placeholder="Qwen/Qwen3-VL-8B-Instruct"
              />
            </label>
            <label>
              Порог{" "}
              <input
                type="text"
                value={vlmThreshold}
                onChange={(e) => setVlmThreshold(e.target.value)}
                className="vlm-thresh-input"
              />
            </label>
            <button
              type="button"
              className="btn-primary"
              disabled={!activePageId || pageLines.length === 0 || busyAction !== null}
              onClick={() => void handleVerifyPage()}
            >
              {busyAction === "verify" ? "Сверка..." : "Запустить сверку"}
            </button>
          </div>
        )}

        {error && <div className="error-banner">{error}</div>}
        {statusNotice && !error && <div className="notice-banner">{statusNotice}</div>}

        <div className="top-split">
          <PageCanvas page={activePage} selectedLineId={selectedLineId} onSelectLine={setSelectedLineId} />
          <VirtualizedLineList
            lines={pageLines}
            selectedLineId={selectedLineId}
            onlyFlagged={onlyFlagged}
            onToggleOnlyFlagged={setOnlyFlagged}
            onSelectLine={setSelectedLineId}
          />
        </div>

        <LineStripEditor
          pageId={activePageId}
          line={selectedLine}
          onSave={handleSaveLine}
          onNextFlagged={() => void handleNextFlagged()}
        />
      </main>
    </div>
  );
}
