export interface DiffSegment {
  text: string;
  changed: boolean;
}

/**
 * Compute character-level diff highlight segments for comparing two line hypotheses.
 */
export function computeSideDiff(
  sourceText: string,
  otherText: string
): { left: DiffSegment[]; right: DiffSegment[] } {
  const a = Array.from(sourceText);
  const b = Array.from(otherText);
  const n = a.length;
  const m = b.length;

  // Guard against degenerate very long lines
  if (n * m > 40000) {
    return {
      left: [{ text: sourceText, changed: sourceText !== otherText }],
      right: [{ text: otherText, changed: sourceText !== otherText }],
    };
  }

  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = (dp[i + 1][j + 1] + 1) as number;
      } else {
        const d1 = dp[i + 1][j];
        const d2 = dp[i][j + 1];
        dp[i][j] = d1 >= d2 ? d1 : d2;
      }
    }
  }

  const leftOps: Array<{ ch: string; changed: boolean }> = [];
  const rightOps: Array<{ ch: string; changed: boolean }> = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      leftOps.push({ ch: a[i], changed: false });
      rightOps.push({ ch: b[j], changed: false });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      leftOps.push({ ch: a[i], changed: true });
      i++;
    } else {
      rightOps.push({ ch: b[j], changed: true });
      j++;
    }
  }
  while (i < n) {
    leftOps.push({ ch: a[i++], changed: true });
  }
  while (j < m) {
    rightOps.push({ ch: b[j++], changed: true });
  }

  const collapse = (ops: Array<{ ch: string; changed: boolean }>): DiffSegment[] => {
    const out: DiffSegment[] = [];
    for (const op of ops) {
      const prev = out[out.length - 1];
      if (prev && prev.changed === op.changed) {
        prev.text += op.ch;
      } else {
        out.push({ text: op.ch, changed: op.changed });
      }
    }
    return out;
  };

  return { left: collapse(leftOps), right: collapse(rightOps) };
}
