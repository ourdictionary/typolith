import { useVirtualizer } from "@tanstack/react-virtual";
import {
  BookA,
  ChevronDown,
  FilePlus2,
  LayoutGrid,
  List,
  ListChecks,
  PanelLeftClose,
  PanelLeftOpen,
  ReplaceAll,
  Search,
  ShieldCheck,
  Sparkles,
  SpellCheck2,
  Trash2,
  Wand2,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import { pageThumbUrl } from "../platform";
import type { PageSummary, ProjectStats, SearchHit, SearchMatchedSpan, SearchMode } from "../types";

type PageFilter = "all" | "flagged" | "done";
type SidebarView = "thumbs" | "list";

function renderHighlightedHitText(text: string, spans?: SearchMatchedSpan[]): React.ReactNode {
  if (!spans || spans.length === 0) return text;
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  const parts: React.ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < sorted.length; i += 1) {
    const sp = sorted[i];
    if (sp.start < cursor || sp.end <= sp.start || sp.end > text.length) continue;
    if (sp.start > cursor) {
      parts.push(<span key={`t-${i}`}>{text.slice(cursor, sp.start)}</span>);
    }
    parts.push(
      <mark key={`m-${i}`} className="search-hit-mark">
        {text.slice(sp.start, sp.end)}
      </mark>
    );
    cursor = sp.end;
  }
  if (cursor < text.length) {
    parts.push(<span key="tail">{text.slice(cursor)}</span>);
  }
  return parts.length > 0 ? parts : text;
}

interface PageSidebarProps {
  pages: PageSummary[];
  stats?: ProjectStats | null;
  activePageId: string | null;
  selectedPageIds: string[];
  query: string;
  searchMode: SearchMode;
  searchHits: SearchHit[];
  collapsed: boolean;
  busy?: boolean;
  imageVersion?: number;
  t: Messages;
  onChangeQuery: (q: string) => void;
  onChangeSearchMode: (m: SearchMode) => void;
  onSelectPage: (pageId: string) => void;
  onToggleSelectPage: (pageId: string, shiftKey: boolean, visibleOrder: string[]) => void;
  onSelectAllPages: (pageIds: string[]) => void;
  onClearSelectedPages: () => void;
  onRequestDeletePages: (pageIds: string[]) => void;
  onSelectHit: (hit: SearchHit) => void;
  onToggleCollapse: () => void;
  onOpenImport: () => void;
  onOpenReplace: () => void;
  onOpenQa: () => void;
  onOpenClusters: () => void;
  onOpenQuickReview: () => void;
  onOpenStructure: () => void;
  onOpenIntelligence: () => void;
  onJumpFlagged?: () => void;
  searchInputRef: React.RefObject<HTMLInputElement | null>;
}

export function PageSidebar({
  pages,
  stats = null,
  activePageId,
  selectedPageIds,
  query,
  searchMode,
  searchHits,
  collapsed,
  busy = false,
  imageVersion = 0,
  t,
  onChangeQuery,
  onChangeSearchMode,
  onSelectPage,
  onToggleSelectPage,
  onSelectAllPages,
  onClearSelectedPages,
  onRequestDeletePages,
  onSelectHit,
  onToggleCollapse,
  onOpenImport,
  onOpenReplace,
  onOpenQa,
  onOpenClusters,
  onOpenQuickReview,
  onOpenStructure,
  onOpenIntelligence,
  onJumpFlagged,
  searchInputRef,
}: PageSidebarProps) {
  const [filter, setFilter] = useState<PageFilter>("all");
  const [viewMode, setViewMode] = useState<SidebarView>("thumbs");
  const [toolsOpen, setToolsOpen] = useState<boolean>(
    () => localStorage.getItem("typolith_sidebar_tools_open") !== "0"
  );
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    localStorage.setItem("typolith_sidebar_tools_open", toolsOpen ? "1" : "0");
  }, [toolsOpen]);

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

  useEffect(() => {
    if (collapsed) return;
    const timer = window.setTimeout(() => {
      rowVirtualizer.measure();
    }, 380);
    return () => window.clearTimeout(timer);
  }, [collapsed, rowVirtualizer]);

  const totalBookLines = stats?.lines ?? 0;
  const verifiedBookPct = totalBookLines > 0 ? Math.round(((stats?.verified ?? 0) / totalBookLines) * 100) : 0;
  const verifiedBarPct = totalBookLines > 0 ? ((stats?.verified ?? 0) / totalBookLines) * 100 : 0;
  const flaggedBarPct = totalBookLines > 0 ? ((stats?.flagged ?? 0) / totalBookLines) * 100 : 0;

  return (
    <aside className={collapsed ? "sidebar collapsed" : "sidebar"}>
      <div className="sidebar-collapsed-rail" aria-hidden={!collapsed}>
        <button
          type="button"
          className="tb-icon-btn sidebar-expand-btn"
          onClick={onToggleCollapse}
          tabIndex={collapsed ? 0 : -1}
          data-tooltip={t.expandSidebar}
          aria-label={t.expandSidebar}
        >
          <PanelLeftOpen size={17} />
        </button>
        <span className="collapsed-page-tag mono-num">{activePageId ?? "—"}</span>
      </div>
      <div
        className="sidebar-inner"
        aria-hidden={collapsed}
        inert={collapsed ? true : undefined}
      >
      <div className="sidebar-head">
        <div className="sidebar-title-row">
          <div className="sidebar-title-left">
            <span className="sidebar-section-title">{t.pagesHeader}</span>
            <span className="sidebar-count-pill mono-num">{pages.length}</span>
          </div>
          <div className="sidebar-head-actions">
            <button
              type="button"
              className="mini-icon"
              onClick={onToggleCollapse}
              data-tooltip={t.collapseSidebar}
              aria-label={t.collapseSidebar}
            >
              <PanelLeftClose size={15} />
            </button>
          </div>
        </div>
        {stats && stats.lines > 0 && (
          <div className="sidebar-progress-box">
            <div className="sidebar-progress-row">
              <span className="sidebar-progress-text mono-num">
                <strong>{stats.verified}</strong>/{stats.lines}{" "}
                <span className="muted">{t.verifiedOf}</span>{" "}
                <span className="sidebar-progress-pct">· {verifiedBookPct}%</span>
              </span>
              {stats.flagged > 0 && onJumpFlagged && (
                <button
                  type="button"
                  className="sidebar-flagged-pill mono-num"
                  onClick={onJumpFlagged}
                  data-tooltip={t.jumpFlaggedTitle}
                  aria-label={t.jumpFlaggedTitle}
                >
                  {stats.flagged} {t.flaggedCount}
                </button>
              )}
            </div>
            <div className="sidebar-progress-track">
              <div className="progress-fill-verified" style={{ width: `${verifiedBarPct}%` }} />
              <div className="progress-fill-flagged" style={{ width: `${flaggedBarPct}%` }} />
            </div>
          </div>
        )}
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
        <div
          className={query.trim() ? "smooth-collapse is-open" : "smooth-collapse"}
          aria-hidden={!query.trim()}
          inert={!query.trim() ? true : undefined}
        >
          <div className="smooth-collapse-inner">
            <div className="search-mode-bar" role="radiogroup" aria-label={t.searchPlaceholder}>
              {(
                [
                  { id: "both", label: t.searchModeAll },
                  { id: "diplomatic", label: t.searchModeDiplomatic },
                  { id: "modern", label: t.searchModeModern },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  role="radio"
                  aria-checked={searchMode === opt.id}
                  className={searchMode === opt.id ? "filter-pill active" : "filter-pill"}
                  onClick={() => onChangeSearchMode(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div
        className={!query.trim() ? "smooth-collapse is-open" : "smooth-collapse"}
        aria-hidden={Boolean(query.trim())}
        inert={query.trim() ? true : undefined}
      >
        <div className="smooth-collapse-inner">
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
                data-tooltip={t.viewThumbs}
              >
                <LayoutGrid size={14} />
              </button>
              <button
                type="button"
                className={viewMode === "list" ? "mini-icon active" : "mini-icon"}
                onClick={() => setViewMode("list")}
                data-tooltip={t.viewList}
              >
                <List size={14} />
              </button>
            </div>
          </div>
        </div>
      </div>

      <div
        className={!query.trim() && selectedPageIds.length > 0 ? "smooth-collapse is-open" : "smooth-collapse"}
        aria-hidden={Boolean(query.trim()) || selectedPageIds.length === 0}
        inert={query.trim() || selectedPageIds.length === 0 ? true : undefined}
      >
        <div className="smooth-collapse-inner">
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
              <button
                type="button"
                className="selection-danger-btn"
                disabled={busy}
                onClick={() => onRequestDeletePages(selectedPageIds)}
              >
                <Trash2 size={12} />
                <span>{t.deleteSelectedPagesBtn}</span>
              </button>
            </div>
          </div>
        </div>
      </div>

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
                {hit.match_layer === "modern" && (
                  <span className="search-layer-pill">{t.searchModernBadge}</span>
                )}
              </div>
              <div className="nav-hit-text archival-text">
                {renderHighlightedHitText(hit.text, hit.matched_spans)}
              </div>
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
                    data-tooltip={t.selectPageCheckbox}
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
                      <span className="nav-title-left">
                        <span className="mono-num">{p.id}</span>
                        {p.enhanced_mode && (
                          <span
                            className="nav-enhanced-badge"
                            data-tooltip={p.enhanced_mode === "deep" ? t.scanEnhanceDeep : t.scanEnhanceLight}
                          >
                            <Wand2 size={11} />
                          </span>
                        )}
                      </span>
                      <span className="nav-title-right">
                        <span className="nav-badge-count mono-num">{p.line_count}</span>
                        <button
                          type="button"
                          className="nav-delete-btn"
                          disabled={busy}
                          onClick={(e) => {
                            e.stopPropagation();
                            onRequestDeletePages([p.id]);
                          }}
                          data-tooltip={t.deletePageBtn}
                          aria-label={`${t.deletePageBtn}: ${p.id}`}
                        >
                          <Trash2 size={13} />
                        </button>
                      </span>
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

      <div className="sidebar-tools-section">
        <button
          type="button"
          className="sidebar-tools-toggle"
          aria-expanded={toolsOpen}
          onClick={() => setToolsOpen((o) => !o)}
        >
          <span>{t.sidebarToolsHeader}</span>
          <ChevronDown
            size={14}
            className={toolsOpen ? "sidebar-tools-chevron open" : "sidebar-tools-chevron"}
          />
        </button>
        <div
          className={toolsOpen ? "smooth-collapse is-open" : "smooth-collapse"}
          aria-hidden={!toolsOpen}
          inert={!toolsOpen ? true : undefined}
        >
          <div className="smooth-collapse-inner">
            <div className="sidebar-tools-grid">
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenReplace}
                data-tooltip={t.replaceTitle}
              >
                <ReplaceAll size={14} />
                <span>{t.sidebarToolReplace}</span>
              </button>
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenQa}
                data-tooltip={t.qaBtnTitle}
              >
                <ShieldCheck size={14} />
                <span>{t.sidebarToolQa}</span>
              </button>
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenQuickReview}
                data-tooltip={t.quickReviewBtnTitle}
              >
                <ListChecks size={14} />
                <span>{t.sidebarToolQuickReview}</span>
              </button>
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenClusters}
                data-tooltip={t.clustersBtnTitle}
              >
                <SpellCheck2 size={14} />
                <span>{t.sidebarToolClusters}</span>
              </button>
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenStructure}
                data-tooltip={t.structureBtnTitle}
              >
                <BookA size={14} />
                <span>{t.sidebarToolStructure}</span>
              </button>
              <button
                type="button"
                className="sidebar-tool-btn"
                onClick={onOpenIntelligence}
                data-tooltip={t.intelligenceBtnTitle}
              >
                <Sparkles size={14} />
                <span>{t.sidebarToolIntelligence}</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="sidebar-footer">
        <button type="button" className="sidebar-import-btn" onClick={onOpenImport}>
          <FilePlus2 size={16} />
          <span>{t.importMore}</span>
        </button>
      </div>
      </div>
    </aside>
  );
}
