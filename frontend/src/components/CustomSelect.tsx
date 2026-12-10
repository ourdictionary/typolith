import { Check, ChevronDown } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

export interface SelectOption<T extends string = string> {
  value: T;
  label: string;
  description?: string;
  badge?: string;
  disabled?: boolean;
  dotColor?: string;
}

interface CustomSelectProps<T extends string = string> {
  value: T;
  options: Array<SelectOption<T>>;
  onChange: (value: T) => void;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
  menuClassName?: string;
  size?: "sm" | "md";
  ariaLabel?: string;
  tooltip?: string;
}

interface MenuCoords {
  top: number;
  left: number;
  minWidth: number;
  maxHeight: number;
  placement: "bottom" | "top";
}

export function CustomSelect<T extends string = string>({
  value,
  options,
  onChange,
  disabled = false,
  placeholder,
  className = "",
  menuClassName = "",
  size = "md",
  ariaLabel,
  tooltip,
}: CustomSelectProps<T>) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<MenuCoords | null>(null);
  const [highlightedIndex, setHighlightedIndex] = useState<number>(-1);

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const selectedOption = options.find((opt) => opt.value === value);

  const findNextEnabled = useCallback(
    (startIndex: number, step: 1 | -1): number => {
      if (options.length === 0) return -1;
      for (let offset = 0; offset < options.length; offset += 1) {
        const idx = (startIndex + offset * step + options.length) % options.length;
        if (!options[idx].disabled) return idx;
      }
      return -1;
    },
    [options]
  );

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const minW = Math.max(rect.width, size === "sm" ? 176 : 230);
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const placeTop = spaceBelow < 240 && spaceAbove > spaceBelow;
    const maxHeight = Math.max(140, Math.min(520, placeTop ? spaceAbove : spaceBelow));
    const clampedLeft = Math.max(
      8,
      Math.min(rect.left, window.innerWidth - minW - 8)
    );
    const top = placeTop ? rect.top - 6 : rect.bottom + 6;
    setCoords({
      top,
      left: clampedLeft,
      minWidth: minW,
      maxHeight,
      placement: placeTop ? "top" : "bottom",
    });
  }, [size]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const selIdx = options.findIndex((o) => o.value === value && !o.disabled);
    setHighlightedIndex(selIdx >= 0 ? selIdx : findNextEnabled(0, 1));
  }, [open, updatePosition, options, value, findNextEnabled]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (evt: MouseEvent) => {
      const target = evt.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) {
        return;
      }
      setOpen(false);
    };
    const onResize = () => setOpen(false);
    const onScroll = (evt: Event) => {
      const target = evt.target as Node | null;
      if (target && menuRef.current?.contains(target)) return;
      setOpen(false);
    };

    const onKeyDownCapture = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        evt.preventDefault();
        evt.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    window.addEventListener("mousedown", onDocDown);
    window.addEventListener("resize", onResize);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("keydown", onKeyDownCapture, true);
    return () => {
      window.removeEventListener("mousedown", onDocDown);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("keydown", onKeyDownCapture, true);
    };
  }, [open]);

  const handleSelect = (opt: SelectOption<T>) => {
    if (opt.disabled) return;
    onChange(opt.value);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handleKeyDown = (evt: React.KeyboardEvent) => {
    if (disabled) return;
    if (!open) {
      if (evt.key === "Enter" || evt.key === " " || evt.key === "ArrowDown" || evt.key === "ArrowUp") {
        evt.preventDefault();
        setOpen(true);
      }
      return;
    }
    if (evt.key === "Escape") {
      evt.preventDefault();
      evt.stopPropagation();
      setOpen(false);
      triggerRef.current?.focus();
      return;
    }
    if (evt.key === "ArrowDown") {
      evt.preventDefault();
      setHighlightedIndex((prev) => findNextEnabled(prev + 1, 1));
      return;
    }
    if (evt.key === "ArrowUp") {
      evt.preventDefault();
      setHighlightedIndex((prev) => findNextEnabled((prev <= 0 ? options.length : prev) - 1, -1));
      return;
    }
    if (evt.key === "Enter" || evt.key === " ") {
      evt.preventDefault();
      if (highlightedIndex >= 0 && options[highlightedIndex]) {
        handleSelect(options[highlightedIndex]);
      }
    }
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label={ariaLabel}
        data-tooltip={tooltip}
        disabled={disabled}
        className={[
          "csel-trigger",
          size === "sm" ? "csel-trigger-sm" : "csel-trigger-md",
          open ? "is-open" : "",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
        onClick={() => !disabled && setOpen((v) => !v)}
        onKeyDown={handleKeyDown}
      >
        <span className="csel-value">
          {selectedOption?.dotColor && (
            <span
              className="csel-dot"
              style={{ backgroundColor: selectedOption.dotColor }}
              aria-hidden="true"
            />
          )}
          <span className="csel-label">
            {selectedOption ? selectedOption.label : placeholder ?? ""}
          </span>
        </span>
        <ChevronDown
          size={size === "sm" ? 13 : 15}
          className={open ? "csel-chevron rotated" : "csel-chevron"}
          aria-hidden="true"
        />
      </button>

      {open &&
        coords &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            data-typolith-portal="true"
            className={[
              "csel-menu",
              coords.placement === "top" ? "csel-menu-top" : "csel-menu-bottom",
              menuClassName,
            ]
              .filter(Boolean)
              .join(" ")}
            style={{
              top: `${coords.top}px`,
              left: `${coords.left}px`,
              minWidth: `${coords.minWidth}px`,
              maxHeight: `${coords.maxHeight}px`,
            }}
            onKeyDown={handleKeyDown}
          >
            {options.map((opt, idx) => {
              const isSelected = opt.value === value;
              const isHighlighted = idx === highlightedIndex;
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  disabled={opt.disabled}
                  className={[
                    "csel-option",
                    isSelected ? "is-selected" : "",
                    isHighlighted ? "is-highlighted" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onMouseEnter={() => !opt.disabled && setHighlightedIndex(idx)}
                  onClick={() => handleSelect(opt)}
                >
                  {opt.dotColor && (
                    <span
                      className="csel-dot"
                      style={{ backgroundColor: opt.dotColor }}
                      aria-hidden="true"
                    />
                  )}
                  <span className="csel-option-text">
                    <span className="csel-option-main">
                      <span>{opt.label}</span>
                      {opt.badge && <span className="csel-badge mono-num">{opt.badge}</span>}
                    </span>
                    {opt.description && <span className="csel-desc">{opt.description}</span>}
                  </span>
                  {isSelected && <Check size={15} className="csel-check" aria-hidden="true" />}
                </button>
              );
            })}
          </div>,
          document.body
        )}
    </>
  );
}
