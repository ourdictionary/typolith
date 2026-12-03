export type ScriptRunKind = "default" | "cs" | "greek";

export interface ScriptRun {
  text: string;
  script: ScriptRunKind;
}

const CS_EXCLUSIVE_RE =
  /[\u0460\u0461\u0464-\u0471\u0474-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F]/;
const GREEK_RE = /[\u0370-\u03FF\u1F00-\u1FFF]/;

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
