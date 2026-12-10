import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

interface TooltipState {
  text: string;
  target: HTMLElement;
}

function resolveTooltipAnchor(node: EventTarget | null): HTMLElement | null {
  if (!(node instanceof Element)) return null;
  const el = node.closest("[data-tooltip]");
  if (!(el instanceof HTMLElement)) return null;
  if (el.getAttribute("aria-expanded") === "true" || el.closest('[aria-expanded="true"]')) {
    return null;
  }
  const text = (el.getAttribute("data-tooltip") ?? "").trim();
  if (!text) return null;
  const visible = (el.innerText ?? el.textContent ?? "").trim();
  if (visible && visible.toLowerCase() === text.toLowerCase()) {
    return null;
  }
  return el;
}

export function GlobalTooltip() {
  const [active, setActive] = useState<TooltipState | null>(null);
  const [coords, setCoords] = useState<{ left: number; top: number } | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    const clearTimer = () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };

    const hide = () => {
      clearTimer();
      setActive(null);
      setCoords(null);
    };

    const scheduleShow = (target: HTMLElement, delayMs: number) => {
      clearTimer();
      const text = (target.getAttribute("data-tooltip") ?? "").trim();
      if (!text) return;
      if (delayMs <= 0) {
        setActive({ text, target });
        return;
      }
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        if (!target.isConnected) return;
        if (target.getAttribute("aria-expanded") === "true") return;
        const latest = (target.getAttribute("data-tooltip") ?? "").trim();
        if (latest) {
          setActive({ text: latest, target });
        }
      }, delayMs);
    };

    const onMouseOver = (e: MouseEvent) => {
      const anchor = resolveTooltipAnchor(e.target);
      if (!anchor) {
        hide();
        return;
      }
      scheduleShow(anchor, 260);
    };

    const onMouseOut = (e: MouseEvent) => {
      const from = (e.target as Element | null)?.closest?.("[data-tooltip]");
      if (!from) return;
      const to = (e.relatedTarget as Element | null)?.closest?.("[data-tooltip]");
      if (from !== to) hide();
    };

    const onFocusIn = (e: FocusEvent) => {
      const anchor = resolveTooltipAnchor(e.target);
      if (!anchor) return;
      scheduleShow(anchor, 320);
    };

    const onFocusOut = () => hide();
    const onMouseDown = () => hide();
    const onScroll = () => hide();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") hide();
    };

    document.addEventListener("mouseover", onMouseOver);
    document.addEventListener("mouseout", onMouseOut);
    document.addEventListener("focusin", onFocusIn);
    document.addEventListener("focusout", onFocusOut);
    document.addEventListener("mousedown", onMouseDown, true);
    document.addEventListener("scroll", onScroll, true);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      clearTimer();
      document.removeEventListener("mouseover", onMouseOver);
      document.removeEventListener("mouseout", onMouseOut);
      document.removeEventListener("focusin", onFocusIn);
      document.removeEventListener("focusout", onFocusOut);
      document.removeEventListener("mousedown", onMouseDown, true);
      document.removeEventListener("scroll", onScroll, true);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, []);

  useLayoutEffect(() => {
    if (!active || !tipRef.current) {
      setCoords(null);
      return;
    }
    const anchorRect = active.target.getBoundingClientRect();
    const tipRect = tipRef.current.getBoundingClientRect();
    const pad = 8;
    const gap = 7;

    let top = anchorRect.bottom + gap;
    if (top + tipRect.height > window.innerHeight - pad) {
      const above = anchorRect.top - tipRect.height - gap;
      top = above >= pad ? above : Math.max(pad, window.innerHeight - tipRect.height - pad);
    }

    let left = anchorRect.left + anchorRect.width / 2 - tipRect.width / 2;
    left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
    setCoords({ left: Math.round(left), top: Math.round(top) });
  }, [active]);

  if (!active || typeof document === "undefined") return null;

  return createPortal(
    <div
      ref={tipRef}
      role="tooltip"
      className="global-tooltip"
      style={{
        left: `${coords?.left ?? -9999}px`,
        top: `${coords?.top ?? -9999}px`,
        opacity: coords ? 1 : 0,
      }}
    >
      {active.text}
    </div>,
    document.body
  );
}
