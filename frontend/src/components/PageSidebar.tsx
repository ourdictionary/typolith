import { useVirtualizer } from "@tanstack/react-virtual";
import {
  BookA,
  FilePlus2,
  LayoutGrid,
  List,
  PanelLeftClose,
  PanelLeftOpen,
  ReplaceAll,
  Search,
  ShieldCheck,
  SpellCheck2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import { pageThumbUrl } from "../platform";
import type { PageSummary, SearchHit } from "../types";

type PageFilter = "all" | "flagged" | "done";
type SidebarView = "thumbs" | "list";

interface PageSidebarProps {
  pages: PageSummary[];
  activePageId: string | null;
  selectedPageIds: string[];
  query: string;
  searchHits: SearchHit[];
  collapsed: boolean;
  imageVersion?: number;
  t: Messages;
  onChangeQuery: (q: string) => void;
  onSelectPage: (pageId: string) => void;
  onToggleSelectPage: (pageId: string, shiftKey: boolean, visibleOrder: string[]) => void;
  onSelectAllPages: (pageIds: string[]) => void;
  onClearSelectedPages: () => void;
  onSelectHit: (hit: SearchHit) => void;
  onToggleCollapse: () => void;
  onOpenImport: () => void;
  onOpenReplace: () => void;
  onOpenQa: () => void;
  onOpenClusters: () => void;
  onOpenStructure: () => void;
  searchInputRef: React.RefObject<HTMLInputElement | null>;
}

export function PageSidebar({
  pages,
  activePageId,
  selectedPageIds,
  query,
  searchHits,
  collapsed,
  imageVersion = 0,
  t,
  onChangeQuery,
  onSelectPage,
  onToggleSelectPage,
  onSelectAllPages,
  onClearSelectedPages,
  onSelectHit,
  onToggleCollapse,
  onOpenImport,
  onOpenReplace,
  onOpenQa,
  onOpenClusters,
  onOpenStructure,
  searchInputRef,
}: PageSidebarProps) {
  const [filter, setFilter] = useState<PageFilter>("all");
  const [viewMode, setViewMode] = useState<SidebarView>("thumbs");
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const filteredPages = useMemo(() => {
    if (filter === "flagged") return pages.filter((p) => p.flagged_count > 0);
    if (filter === "done") {
      return pages.filter((p) => p.line_count > 0 && p.verified_count >= p.line_count);
    }
    return pages;
  }, [pages, filter]);

  const filteredIds = useMemo(() => filteredPages.map((p) => p.id), [filteredPages]);
  const selectedSet = useMemo(() => new Set(selectedPageIds), [selectedPageIds]);

  const rowVirtualizer = useVirtualizer({
    count: filteredPages.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => (viewMode === "thumbs" ? 116 : 64),
    overscan: 6,
  });

  useEffect(() => {
    rowVirtualizer.measure();
  }, [viewMode, rowVirtualizer]);

  if (collapsed) {
    return (
      <aside className="sidebar collapsed">
        <button
          type="button"
          className="tb-icon-btn sidebar-expand-btn"
          onClick={onToggleCollapse}
          title={t.expandSidebar}
        >
          <PanelLeftOpen size={17} />
        </button>
        <span className="collapsed-page-tag mono-num">{activePageId ?? "—"}</span>
      </aside>
    );
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <div className="sidebar-title-row">
          <span className="sidebar-section-title">{t.pagesHeader}</span>
          <div className="sidebar-head-actions">
            <button
              type="button"
              className="mini-icon"
              onClick={onOpenReplace}
              title={t.replaceTitle}
              aria-label={t.replaceTitle}
            >
              <ReplaceAll size={15} />
            </button>
            <button
              type="button"
              className="mini-icon"
              onClick={onOpenQa}
              title={t.qaBtnTitle}
              aria-label={t.qaBtnTitle}
            >
              <ShieldCheck size={15} />
            </button>
            <button
              type="button"
              className="mini-icon"
              onClick={onOpenClusters}
              title={t.clustersBtnTitle}
              aria-label={t.clustersBtnTitle}
            >
              <SpellCheck2 size={15} />
            </button>
            <button
              type="button"
              className="mini-icon"
              onClick={onOpenStructure}
              title={t.structureBtnTitle}
              aria-label={t.structureBtnTitle}
            >
              <BookA size={15} />
            </button>
            <button
              type="button"
              className="mini-icon"
              onClick={onToggleCollapse}
              title={t.collapseSidebar}
              aria-label={t.collapseSidebar}
            >
              <PanelLeftClose size={15} />
            </button>
          </div>
        </div>
        <div className="search-input-wrap">
          <Search size={15} className="search-icon" />
          <input
            ref={searchInputRef}
            type="search"
            value={query}
            onChange={(e) => onChangeQuery(e.target.value)}
            placeholder={t.searchPlaceholder}
          />
        </div>
      </div>

      {!query.trim() && (
        <div className="sidebar-controls">
          <div className="filter-pills">
            <button
              type="button"
              className={filter === "all" ? "filter-pill active" : "filter-pill"}
              onClick={() => setFilter("all")}
            >
              {t.filterAll}
            </button>
            <button
              type="button"
              className={filter === "flagged" ? "filter-pill active" : "filter-pill"}
              onClick={() => setFilter("flagged")}
            >
              {t.filterFlagged}
            </button>
            <button
              type="button"
              className={filter === "done" ? "filter-pill active" : "filter-pill"}
              onClick={() => setFilter("done")}
            >
              {t.filterDone}
            </button>
          </div>

          <div className="view-toggle">
            <button
              type="button"
              className={viewMode === "thumbs" ? "mini-icon active" : "mini-icon"}
              onClick={() => setViewMode("thumbs")}
              title={t.viewThumbs}
            >
              <LayoutGrid size={15} />
            </button>
            <button
              type="button"
              className={viewMode === "list" ? "mini-icon active" : "mini-icon"}
              onClick={() => setViewMode("list")}
              title={t.viewList}
            >
              <List size={15} />
            </button>
          </div>
        </div>
      )}

      {!query.trim() && selectedPageIds.length > 0 && (
        <div className="sidebar-selection-bar">
          <span className="selection-count mono-num">
            {t.selectedPagesCount} {selectedPageIds.length}
          </span>
          <div className="selection-actions">
            {selectedPageIds.length < filteredIds.length && (
              <button
                type="button"
                className="selection-link-btn"
                onClick={() => onSelectAllPages(filteredIds)}
              >
                {t.selectAllPages} ({filteredIds.length})
              </button>
            )}
            <button
              type="button"
              className="selection-link-btn"
              onClick={onClearSelectedPages}
            >
              {t.clearPageSelection}
            </button>
          </div>
        </div>
      )}

      {query.trim() ? (
        <ul className="nav-list">
          {searchHits.map((hit) => (
            <li
              key={`${hit.page_id}-${hit.line_id}`}
              className={hit.page_id === activePageId ? "nav-hit active" : "nav-hit"}
              onClick={() => onSelectHit(hit)}
            >
              <div className="nav-hit-top">
                <span className="mono-num">{hit.page_id}</span>
                <span className={`status-dot status-${hit.status}`} />
                <span className="mono-num muted">{hit.line_id}</span>
              </div>
              <div className="nav-hit-text archival-text">{hit.text}</div>
            </li>
          ))}
        </ul>
      ) : (
        <div ref={scrollRef} className="nav-virtual-scroll">
          <div
            style={{
              height: `${rowVirtualizer.getTotalSize()}px`,
              width: "100%",
              position: "relative",
            }}
          >
            {rowVirtualizer.getVirtualItems().map((vRow) => {
              const p = filteredPages[vRow.index];
              if (!p) return null;
              const isActive = p.id === activePageId;
              const isChecked = selectedSet.has(p.id);
              const pct = p.line_count > 0 ? Math.round((p.verified_count / p.line_count) * 100) : 0;
              return (
                <div
                  key={`${viewMode}-${p.id}`}
                  className={`nav-item ${viewMode === "thumbs" ? "with-thumb" : ""} ${
                    isActive ? "active" : ""
                  } ${isChecked ? "is-checked" : ""}`}
                  onClick={() => onSelectPage(p.id)}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: `${vRow.size}px`,
                    transform: `translateY(${vRow.start}px)`,
                  }}
                >
                  <label
                    className="page-check-wrap"
                    onClick={(e) => e.stopPropagation()}
                    title={t.selectPageCheckbox}
                  >
                    <input
                      type="checkbox"
                      className="page-check-input"
                      checked={isChecked}
                      onChange={() => {}}
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleSelectPage(p.id, e.shiftKey, filteredIds);
                      }}
                      aria-label={`${t.selectPageCheckbox}: ${p.id}`}
                    />
                  </label>
                  {viewMode === "thumbs" && (
                    <div className="page-thumb-frame">
                      <img src={pageThumbUrl(p.id, 160, imageVersion)} alt={p.id} loading="lazy" />
                    </div>
                  )}
                  <div className="page-meta-col">
                    <div className="nav-title">
                      <span className="mono-num">{p.id}</span>
                      {p.enhanced_mode && (
                        <span
                          className="nav-enhanced-dot"
                          title={p.enhanced_mode === "deep" ? t.scanEnhanceDeep : t.scanEnhanceLight}
                        />
                      )}
                      <span className="nav-badge-count mono-num">{p.line_count}</span>
                    </div>
                    <div className="nav-sub mono-num">
                      {p.flagged_count > 0 ? (
                        <span className="text-disagree">{p.flagged_count} {t.flaggedCount}</span>
                      ) : (
                        <span>{p.verified_count}/{p.line_count} {t.verifiedOf}</span>
                      )}
                    </div>
                    <div className="mini-progress-track">
                      <div className="mini-progress-fill" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="sidebar-footer">
        <button type="button" className="sidebar-import-btn" onClick={onOpenImport}>
          <FilePlus2 size={16} />
          <span>{t.importMore}</span>
        </button>
      </div>
    </aside>
  );
}
