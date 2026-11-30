import { useCallback, useEffect, useMemo, useState } from "react";
import { LineStripEditor } from "./components/LineStripEditor";
import { PageCanvas } from "./components/PageCanvas";
import { apiUrl } from "./platform";
import type { LineStatus, Page, PageSummary, ProjectInfo, SearchHit, TextLine } from "./types";

export default function App() {
  const [project, setProject] = useState<ProjectInfo | null>(null);
  const [pages, setPages] = useState<PageSummary[]>([]);
  const [activePageId, setActivePageId] = useState<string | null>(null);
  const [activePage, setActivePage] = useState<Page | null>(null);
  const [selectedLineId, setSelectedLineId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [error, setError] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    try {
      const [projRes, pagesRes] = await Promise.all([
        fetch(apiUrl("/api/project")),
        fetch(apiUrl("/api/pages")),
      ]);
      if (!projRes.ok || !pagesRes.ok) {
        throw new Error("Не удалось загрузить проект Typolith");
      }
      const projData = (await projRes.json()) as ProjectInfo;
      const pagesData = (await pagesRes.json()) as PageSummary[];
      setProject(projData);
      setPages(pagesData);
      setActivePageId((prev) => prev ?? (pagesData[0]?.id ?? null));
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

  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "F8") {
        evt.preventDefault();
        void handleNextFlagged();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleNextFlagged]);

  async function handleSaveLine(lineId: string, text: string, status: LineStatus) {
    if (!activePageId) return;
    const res = await fetch(
      apiUrl(`/api/pages/${encodeURIComponent(activePageId)}/lines/${encodeURIComponent(lineId)}`),
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, status }),
      }
    );
    if (!res.ok) return;
    await loadOverview();
    const updatedPage = (await fetch(apiUrl(`/api/pages/${encodeURIComponent(activePageId)}`)).then((r) =>
      r.json()
    )) as Page;
    setActivePage(updatedPage);
  }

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
          <ul className="nav-list">
            {pages.map((p) => (
              <li
                key={p.id}
                className={p.id === activePageId ? "active" : ""}
                onClick={() => setActivePageId(p.id)}
              >
                <div className="nav-title">
                  {p.id} <span className="nav-meta">({p.line_count} стр.)</span>
                </div>
                <div className="nav-sub">
                  спорных: {p.flagged_count} · выверено: {p.verified_count}
                </div>
              </li>
            ))}
          </ul>
        )}
      </aside>

      <main className="workspace">
        {error && <div className="error-banner">{error}</div>}
        <PageCanvas page={activePage} selectedLineId={selectedLineId} onSelectLine={setSelectedLineId} />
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
