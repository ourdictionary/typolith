import type { Page } from "../types";

export type ScriptRunKind = "default" | "cs" | "greek";
export type ResolvedAutoFont = "academic" | "slavonic";

export interface ScriptRun {
  text: string;
  script: ScriptRunKind;
}

const CS_EXCLUSIVE_RE =
  /[\u0460\u0461\u0464-\u0471\u0476-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F]/;
const CS_STRICT_TEST_RE =
  /[\u0405\u0455\u0460\u0461\u0464-\u0471\u0476-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F\u030F\u0311]/;
const GREEK_RE = /[\u0370-\u03FF\u1F00-\u1FFF]/;

export function hasStrictCsChars(text: string): boolean {
  return CS_STRICT_TEST_RE.test(text);
}

const ALL_LETTERS_RE =
  /[A-Za-zÀ-ÖØ-öø-ÿĀ-ž\u0370-\u03FF\u1F00-\u1FFF\u0400-\u052F\u1C80-\u1C8F\uA640-\uA69F]/g;
const CS_STRICT_RE =
  /[\u0405\u0455\u0460\u0461\u0464-\u0471\u0476-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F\u030F\u0311]/g;
const CIVIL_STRONG_RE = /[ЭэЁёЎўҐґЄєЇїA-Za-zÀ-ÖØ-öø-ÿĀ-ž]/g;
const GREEK_LETTER_RE = /[\u0370-\u03FF\u1F00-\u1FFF]/g;

/**
 * Infer the best archival display font preset from recognized page text,
 * falling back to the selected model name and project script profile.
 */
export function inferEffectiveFontPreset(
  page: Page | null,
  selectedModel: string,
  scriptProfile?: string
): ResolvedAutoFont {
  const text = page
    ? page.regions
        .flatMap((r) => r.lines)
        .map((l) => l.text)
        .join(" ")
    : "";
  const totalLetters = text.match(ALL_LETTERS_RE)?.length ?? 0;

  if (totalLetters >= 15) {
    const greekCount = text.match(GREEK_LETTER_RE)?.length ?? 0;
    if (greekCount / totalLetters >= 0.15) {
      return "academic";
    }
    const csStrictCount = text.match(CS_STRICT_RE)?.length ?? 0;
    const civilStrongCount = text.match(CIVIL_STRONG_RE)?.length ?? 0;
    const csRatio = csStrictCount / totalLetters;
    if (
      (csRatio >= 0.035 && csStrictCount >= 4 && csStrictCount > civilStrongCount * 1.5) ||
      (csRatio >= 0.04 && csStrictCount >= 2 && civilStrongCount === 0)
    ) {
      return "slavonic";
    }
    return "academic";
  }

  const modelHint = (selectedModel || "").toLowerCase();
  if (
    /(hsbm|belarus|prereform|pre.?1918|ru_|russian|slovar|dict|greek|polytonic|latin|polish|french|german|english|civil)/.test(
      modelHint
    )
  ) {
    return "academic";
  }
  if (/(cu_|cs_|synodal|prenikon|slavonic|church|ponomar|ostrog|psalter)/.test(modelHint)) {
    return "slavonic";
  }

  if (scriptProfile === "cu-synodal" || scriptProfile === "cu-prenikon") {
    return "slavonic";
  }
  return "academic";
}

function classifyToken(token: string): ScriptRunKind {
  if (CS_EXCLUSIVE_RE.test(token)) return "cs";
  if (GREEK_RE.test(token)) return "greek";
  return "default";
}

/**
 * Split text on whitespace boundaries so any word containing Church Slavonic
 * combining marks / historical letters or Greek letters is shaped as one whole
 * run in the corresponding font, keeping OpenType mark attachment intact.
 */
export function splitScriptRuns(text: string): ScriptRun[] {
  if (!text) return [];
  const rawTokens = text.split(/(\s+)/);
  const runs: ScriptRun[] = [];

  for (let i = 0; i < rawTokens.length; i += 1) {
    const tok = rawTokens[i];
    if (!tok) continue;
    let script: ScriptRunKind;
    if (/^\s+$/.test(tok)) {
      const prev = runs.length > 0 ? runs[runs.length - 1].script : "default";
      let next: ScriptRunKind = "default";
      for (let j = i + 1; j < rawTokens.length; j += 1) {
        if (rawTokens[j] && !/^\s+$/.test(rawTokens[j])) {
          next = classifyToken(rawTokens[j]);
          break;
        }
      }
      script = prev !== "default" && prev === next ? prev : "default";
    } else {
      script = classifyToken(tok);
    }

    if (runs.length > 0 && runs[runs.length - 1].script === script) {
      runs[runs.length - 1].text += tok;
    } else {
      runs.push({ text: tok, script });
    }
  }
  return runs;
}
