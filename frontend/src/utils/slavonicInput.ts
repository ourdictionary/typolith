/**
 * UTN #41 canonical combining-mark ordering, Unicode grapheme inspector,
 * and predictive Slavonic/historical input helpers.
 */

const LAYER_1_BASE_MODIFIERS = new Set([
  "\u0306", // combining breve
  "\u0308", // combining diaeresis
]);

const LAYER_2_BREATHINGS = new Set([
  "\u0486", // combining Cyrillic psili pneumata
  "\u0485", // combining Cyrillic dasia pneumata
]);

const LAYER_3_ACCENTS = new Set([
  "\u0301", // acute (оксия)
  "\u0300", // grave (вария)
  "\u0311", // inverted breve (камора)
  "\u030F", // double grave (кендема)
  "\uA66F", // vzmet
  "\uA67C", // kavyka
  "\u033E", // vertical tilde (ерок)
  "\uA67D", // payerok
  "\u0302", // circumflex
  "\u0304", // macron
  "\u030B", // double acute
]);

const LAYER_5_TITLOS = new Set([
  "\u0483", // titlo
  "\u0487", // pokrytie
  "\u0484", // palatalization
  "\uFE2E", // titlo left half
  "\uFE2F", // titlo right half
  "\u0488", // hundred thousands sign
  "\u0489", // millions sign
]);

const COMBINING_RE = /\p{M}/u;

function isCombining(ch: string): boolean {
  return ch.length > 0 && COMBINING_RE.test(ch);
}

function isCyrillicChar(ch: string): boolean {
  const cp = ch.codePointAt(0) ?? 0;
  return (
    (cp >= 0x0400 && cp <= 0x052f) ||
    (cp >= 0x1c80 && cp <= 0x1c8f) ||
    (cp >= 0x2de0 && cp <= 0x2dff) ||
    (cp >= 0xa640 && cp <= 0xa69f) ||
    (cp >= 0xfe2e && cp <= 0xfe2f)
  );
}

function isLayer4Superscript(ch: string): boolean {
  const cp = ch.codePointAt(0) ?? 0;
  return (
    (cp >= 0x2de0 && cp <= 0x2dff) ||
    (cp >= 0xa674 && cp <= 0xa67b) ||
    (cp >= 0xa69e && cp <= 0xa69f)
  );
}

function utn41Priority(ch: string): number {
  if (LAYER_1_BASE_MODIFIERS.has(ch)) return 1;
  if (LAYER_2_BREATHINGS.has(ch)) return 2;
  if (LAYER_3_ACCENTS.has(ch)) return 3;
  if (isLayer4Superscript(ch)) return 4;
  if (LAYER_5_TITLOS.has(ch)) return 5;
  return 6;
}

function sortAndDedupMarks(marks: string[], useUtn41: boolean): string[] {
  const deduped: string[] = [];
  const seen = new Set<string>();
  for (const m of marks) {
    if (seen.has(m)) continue;
    seen.add(m);
    deduped.push(m);
  }
  if (!useUtn41 || deduped.length <= 1) return deduped;
  return deduped
    .map((m, idx) => ({ m, idx, prio: utn41Priority(m) }))
    .sort((a, b) => (a.prio !== b.prio ? a.prio - b.prio : a.idx - b.idx))
    .map((item) => item.m);
}

export function normalizeUtn41(text: string): string {
  if (!text) return "";
  const out: string[] = [];
  let i = 0;
  const n = text.length;

  while (i < n) {
    const ch = text[i];
    if (isCombining(ch)) {
      let runEnd = i + 1;
      while (runEnd < n && isCombining(text[runEnd])) runEnd += 1;
      const rawMarks = Array.from(text.slice(i, runEnd));
      const useUtn = rawMarks.some((m) => isCyrillicChar(m) || utn41Priority(m) <= 5);
      out.push(...sortAndDedupMarks(rawMarks, useUtn));
      i = runEnd;
      continue;
    }

    const step = (ch.codePointAt(0) ?? 0) > 0xffff ? 2 : 1;
    const baseChar = text.slice(i, i + step);
    const runStart = i + step;
    let runEnd = runStart;
    while (runEnd < n && isCombining(text[runEnd])) runEnd += 1;

    if (runEnd === runStart) {
      out.push(baseChar);
      i = runEnd;
      continue;
    }

    let base = baseChar;
    let marks = Array.from(text.slice(runStart, runEnd));
    const isCyr = isCyrillicChar(base) || marks.some((m) => isCyrillicChar(m));
    if (isCyr) {
      const decomposed = Array.from(base.normalize("NFD"));
      base = decomposed[0] ?? base;
      const preMarks = decomposed.slice(1).filter(isCombining);
      marks = [...preMarks, ...marks];
    }
    const sortedMarks = sortAndDedupMarks(marks, isCyr);
    out.push(base, ...sortedMarks);
    i = runEnd;
  }

  return out.join("").normalize("NFC");
}

export function hasUtn41OrderIssue(text: string): boolean {
  if (!text) return false;
  return normalizeUtn41(text) !== text.normalize("NFC");
}

function findClusterBounds(text: string, pos: number): { start: number; end: number } | null {
  if (!text) return null;
  let idx = Math.max(0, Math.min(pos, text.length - 1));
  if (pos === text.length && text.length > 0) {
    idx = text.length - 1;
  }
  let start = idx;
  while (start > 0 && isCombining(text[start])) {
    start -= 1;
  }
  if (start > 0) {
    const codePrev = text.charCodeAt(start - 1);
    const codeCur = text.charCodeAt(start);
    if (codePrev >= 0xd800 && codePrev <= 0xdbff && codeCur >= 0xdc00 && codeCur <= 0xdfff) {
      start -= 1;
    }
  }
  let end = start + ((text.codePointAt(start) ?? 0) > 0xffff ? 2 : 1);
  while (end < text.length && isCombining(text[end])) {
    end += 1;
  }
  return { start, end };
}

export function normalizeClusterAtCursor(
  text: string,
  cursorPos: number
): { text: string; cursorPos: number } {
  const probe = cursorPos > 0 ? cursorPos - 1 : 0;
  const bounds = findClusterBounds(text, probe);
  if (!bounds) return { text, cursorPos };
  const rawCluster = text.slice(bounds.start, bounds.end);
  const normCluster = normalizeUtn41(rawCluster);
  if (normCluster === rawCluster) return { text, cursorPos };
  const nextText = text.slice(0, bounds.start) + normCluster + text.slice(bounds.end);
  const delta = normCluster.length - rawCluster.length;
  const nextPos =
    cursorPos >= bounds.end
      ? Math.max(0, cursorPos + delta)
      : Math.min(bounds.start + normCluster.length, Math.max(bounds.start, cursorPos));
  return { text: nextText, cursorPos: nextPos };
}

const CODEPOINT_NAMES: Record<number, { ru: string; en: string }> = {
  0x0300: { ru: "вария", en: "grave" },
  0x0301: { ru: "оксия", en: "acute" },
  0x0302: { ru: "циркумфлекс", en: "circumflex" },
  0x0304: { ru: "макрон", en: "macron" },
  0x0306: { ru: "кратка", en: "breve" },
  0x0308: { ru: "трема", en: "diaeresis" },
  0x030b: { ru: "дв. оксия", en: "double acute" },
  0x030f: { ru: "кендема", en: "double grave" },
  0x0311: { ru: "камора", en: "kamora" },
  0x033e: { ru: "ерок", en: "vertical tilde" },
  0x0406: { ru: "І десятеричное", en: "Cyrillic I" },
  0x0407: { ru: "Ї", en: "Cyrillic Yi" },
  0x040e: { ru: "Ў краткое", en: "Short U" },
  0x042a: { ru: "Ъ ер", en: "Hard sign" },
  0x042c: { ru: "Ь ерь", en: "Soft sign" },
  0x0456: { ru: "і десятеричное", en: "cyrillic i" },
  0x0457: { ru: "ї", en: "cyrillic yi" },
  0x045e: { ru: "ў краткое", en: "short u" },
  0x0462: { ru: "Ѣ ять", en: "Yat" },
  0x0463: { ru: "ѣ ять", en: "yat" },
  0x0466: { ru: "Ѧ юс малый", en: "Little Yus" },
  0x0467: { ru: "ѧ юс малый", en: "little yus" },
  0x046a: { ru: "Ѫ юс большой", en: "Big Yus" },
  0x046b: { ru: "ѫ юс большой", en: "big yus" },
  0x0470: { ru: "Ѱ пси", en: "Psi" },
  0x0471: { ru: "ѱ пси", en: "psi" },
  0x0472: { ru: "Ѳ фита", en: "Fita" },
  0x0473: { ru: "ѳ фита", en: "fita" },
  0x0474: { ru: "Ѵ ижица", en: "Izhitsa" },
  0x0475: { ru: "ѵ ижица", en: "izhitsa" },
  0x0476: { ru: "Ѷ ижица с кендемой", en: "Izhitsa dbl grave" },
  0x0477: { ru: "ѷ ижица с кендемой", en: "izhitsa dbl grave" },
  0x0478: { ru: "Ѹ ук диграф", en: "Uk" },
  0x0479: { ru: "ѹ ук диграф", en: "uk" },
  0x047c: { ru: "Ѽ омега с великим апострофом", en: "Omega beautiful" },
  0x047d: { ru: "ѽ омега с великим апострофом", en: "omega beautiful" },
  0x047e: { ru: "Ѿ от", en: "Ot" },
  0x047f: { ru: "ѿ от", en: "ot" },
  0x0483: { ru: "титло", en: "titlo" },
  0x0484: { ru: "смягчение", en: "palatalization" },
  0x0485: { ru: "густое придых.", en: "dasia" },
  0x0486: { ru: "звательце", en: "psili" },
  0x0487: { ru: "покрытие", en: "pokrytie" },
  0x0488: { ru: "тьма", en: "100k sign" },
  0x0489: { ru: "легион", en: "1M sign" },
  0x0405: { ru: "Ѕ зело", en: "Dze" },
  0x0455: { ru: "ѕ зело", en: "dze" },
  0x0460: { ru: "Ѡ омега", en: "Omega" },
  0x0461: { ru: "ѡ омега", en: "omega" },
  0x046e: { ru: "Ѯ кси", en: "Ksi" },
  0x046f: { ru: "ѯ кси", en: "ksi" },
  0x0404: { ru: "Є широкое е", en: "Ukrainian Ye" },
  0x0454: { ru: "є широкое е", en: "ye" },
  0xa640: { ru: "Ꙁ земля", en: "Zemlya" },
  0xa641: { ru: "ꙁ земля", en: "zemlya" },
  0xa64a: { ru: "Ꙋ ук моногр.", en: "Monograph Uk" },
  0xa64b: { ru: "ꙋ ук моногр.", en: "monograph uk" },
  0xa64c: { ru: "Ꙍ широкая омега", en: "Broad Omega" },
  0xa64d: { ru: "ꙍ широкая омега", en: "broad omega" },
  0xa656: { ru: "Ꙗ ять-а", en: "Iotified A" },
  0xa657: { ru: "ꙗ йотир. а", en: "iotified a" },
  0xa66f: { ru: "взмет", en: "vzmet" },
  0xa67c: { ru: "кавыка", en: "kavyka" },
  0xa67d: { ru: "паерок", en: "payerok" },
  0x1c82: { ru: "ᲂ о узкое", en: "narrow o" },
  0x2de0: { ru: "надстр. б", en: "sup. b" },
  0x2de1: { ru: "надстр. в", en: "sup. v" },
  0x2de2: { ru: "надстр. г", en: "sup. g" },
  0x2de3: { ru: "надстр. д", en: "sup. d" },
  0x2de4: { ru: "надстр. ж", en: "sup. zh" },
  0x2de5: { ru: "надстр. з", en: "sup. z" },
  0x2de6: { ru: "надстр. к", en: "sup. k" },
  0x2de7: { ru: "надстр. л", en: "sup. l" },
  0x2de8: { ru: "надстр. м", en: "sup. m" },
  0x2de9: { ru: "надстр. н", en: "sup. n" },
  0x2dea: { ru: "надстр. о", en: "sup. o" },
  0x2deb: { ru: "надстр. п", en: "sup. p" },
  0x2dec: { ru: "надстр. р", en: "sup. r" },
  0x2ded: { ru: "надстр. с", en: "sup. s" },
  0x2dee: { ru: "надстр. т", en: "sup. t" },
  0x2def: { ru: "надстр. х", en: "sup. kh" },
  0x2df0: { ru: "надстр. ц", en: "sup. ts" },
  0x2df1: { ru: "надстр. ч", en: "sup. ch" },
  0x2df2: { ru: "надстр. ш", en: "sup. sh" },
  0x2df3: { ru: "надстр. щ", en: "sup. shch" },
  0x2df6: { ru: "надстр. а", en: "sup. a" },
  0x2df7: { ru: "надстр. е", en: "sup. e" },
  0x2df9: { ru: "надстр. оу", en: "sup. ou" },
  0x2dfa: { ru: "надстр. ѣ", en: "sup. yat" },
  0xfe2e: { ru: "левое полутитло", en: "left titlo half" },
  0xfe2f: { ru: "правое полутитло", en: "right titlo half" },
};

export interface GraphemePartInfo {
  char: string;
  codepoint: string;
  name: string;
}

export interface GraphemeClusterInfo {
  cluster: string;
  start: number;
  end: number;
  parts: GraphemePartInfo[];
}

export function describeGraphemeCluster(
  text: string,
  index: number,
  lang: "ru" | "en"
): GraphemeClusterInfo | null {
  if (!text) return null;
  const bounds = findClusterBounds(text, index);
  if (!bounds) return null;
  const cluster = text.slice(bounds.start, bounds.end);
  const parts: GraphemePartInfo[] = [];

  for (const ch of Array.from(cluster)) {
    const cp = ch.codePointAt(0) ?? 0;
    const hex = `U+${cp.toString(16).toUpperCase().padStart(4, "0")}`;
    const mapped = CODEPOINT_NAMES[cp];
    let name = mapped ? mapped[lang] : "";
    if (!name) {
      if (cp === 0x20) name = lang === "ru" ? "пробел" : "space";
      else if (cp >= 0x2de0 && cp <= 0x2dff) name = lang === "ru" ? "буквотитло" : "superscript";
      else if (isCombining(ch)) name = lang === "ru" ? "знак" : "mark";
      else name = ch;
    }
    parts.push({ char: ch, codepoint: hex, name });
  }
  return { cluster, start: bounds.start, end: bounds.end, parts };
}

export function isSlavonicProfile(scriptProfile?: string): boolean {
  return (
    scriptProfile === "cu-synodal" ||
    scriptProfile === "cu-prenikon" ||
    scriptProfile === "cu-early-print" ||
    scriptProfile === "belarusian-hist" ||
    scriptProfile === "pre-1918"
  );
}

const NOMINA_SACRA_PREFIXES: Array<{ keys: string[]; forms: string[] }> = [
  { keys: ["бг", "бог"], forms: ["бг҃ъ", "бг҃а", "бг҃у", "бг҃омъ", "бж҃е"] },
  { keys: ["гд", "гос"], forms: ["гдⷭ҇ь", "гдⷭ҇а", "гдⷭ҇у", "гдⷭ҇и", "гдⷭ҇нь"] },
  { keys: ["бц", "бог"], forms: ["бцⷣа", "бцⷣы", "бцⷣѣ", "бцⷣу", "бцⷣе"] },
  { keys: ["хр", "хс"], forms: ["хрⷭ҇то́съ", "хрⷭ҇та̀", "хрⷭ҇ту̀", "хрⷭ҇тѐ"] },
  { keys: ["иис", "іис"], forms: ["іи҃съ", "іи҃са", "іи҃су", "іи҃се"] },
  { keys: ["ст", "св"], forms: ["ст҃ы́й", "ст҃а́гѡ", "ст҃ѣ́й", "ст҃у́ю", "ст҃и́тель"] },
  { keys: ["цр", "цар"], forms: ["цр҃ь", "цр҃ѧ̀", "цр҃ю̀", "црⷭ҇тво", "црⷭ҇твіе"] },
  { keys: ["млс", "мил"], forms: ["млⷭ҇ть", "млⷭ҇ти", "млⷭ҇рдіе", "млⷭ҇рдый"] },
  { keys: ["дх", "дух"], forms: ["дх҃ъ", "дх҃а", "дх҃омъ", "дх҃о́вный"] },
  { keys: ["чл", "чел"], forms: ["чл҃вѣ́къ", "чл҃вѣ́ка", "чл҃вѣ́цы", "чл҃вѣ́ческій"] },
  { keys: ["нб", "неб"], forms: ["нб҃о", "нб҃сѐ", "нбⷭ҇ный", "нб҃сѝ"] },
  { keys: ["влд", "вл"], forms: ["влдⷣка", "влдⷣко", "влдⷣцѣ"] },
  { keys: ["прп", "пр"], forms: ["прпⷣбный", "прпⷣбнагѡ", "прⷪ҇ро́къ", "прⷪ҇рцы"] },
  { keys: ["ап"], forms: ["апⷭ҇лъ", "апⷭ҇ла", "апⷭ҇ли"] },
  { keys: ["ев"], forms: ["евⷢ҇ліе", "евⷢ҇ліѧ", "евⷢ҇ли́стъ"] },
  { keys: ["мч"], forms: ["мч҃никъ", "мч҃ницы", "мч҃нкъ"] },
  { keys: ["сн", "сын"], forms: ["сн҃ъ", "сн҃а", "сн҃у", "сн҃о́ве"] },
  { keys: ["оц", "от"], forms: ["оц҃ъ", "оц҃а̀", "оц҃у̀", "ѿ"] },
  { keys: ["дш", "душ"], forms: ["дш҃а̀", "дш҃ѝ", "дш҃у", "дш҃е́вный"] },
  { keys: ["гл"], forms: ["гл҃етъ", "гл҃го́лъ", "гл҃а̀", "гл҃ю"] },
  { keys: ["им"], forms: ["и҆́мѧ", "и҆́мене"] },
];

const LETTER_EXPANSIONS: Record<string, string[]> = {
  е: ["ѣ", "є"],
  о: ["ѡ", "ѻ", "ꙍ"],
  у: ["ꙋ", "ѹ", "оу"],
  и: ["і", "ї", "ѵ"],
  я: ["ѧ", "ꙗ"],
  ю: ["ю", "ѭ"],
  ф: ["ѳ"],
  з: ["ѕ", "ꙁ"],
  к: ["ѯ"],
  кс: ["ѯ"],
  п: ["ѱ"],
  пс: ["ѱ"],
  от: ["ѿ"],
};

function historicalSkeleton(word: string): string {
  return word
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/ѣ|є/g, "е")
    .replace(/і|ї|ѵ|й/g, "и")
    .replace(/ѡ|ѻ|ꙍ|ᲂ/g, "о")
    .replace(/ꙋ|ѹ/g, "у")
    .replace(/оу/g, "у")
    .replace(/ѳ/g, "ф")
    .replace(/ѕ|ꙁ/g, "з")
    .replace(/ѧ|ꙗ/g, "я")
    .replace(/ѯ/g, "кс")
    .replace(/ѱ/g, "пс");
}

function matchPrefixCase(template: string, rawPrefix: string): string {
  if (!rawPrefix) return template;
  const first = rawPrefix[0];
  const isUpperFirst = first === first.toUpperCase() && first !== first.toLowerCase();
  if (!isUpperFirst) return template;
  const chars = Array.from(template);
  if (chars.length === 0) return template;
  chars[0] = chars[0].toUpperCase();
  return chars.join("");
}

export interface SlavonicCompletionItem {
  text: string;
  source: "nomina" | "book" | "letter";
}

export function getSlavonicCompletions(
  prefix: string,
  scriptProfile: string | undefined,
  bookLexicon: string[],
  limit = 5
): SlavonicCompletionItem[] {
  const trimmed = prefix.trim();
  if (!trimmed) return [];
  const skel = historicalSkeleton(trimmed);
  if (!skel) return [];

  const isCu =
    scriptProfile === "cu-synodal" ||
    scriptProfile === "cu-prenikon" ||
    scriptProfile === "cu-early-print" ||
    !scriptProfile;

  const out: SlavonicCompletionItem[] = [];
  const seen = new Set<string>();
  const pushItem = (text: string, source: SlavonicCompletionItem["source"]) => {
    const norm = normalizeUtn41(text);
    if (!norm || norm === trimmed || seen.has(norm)) return;
    seen.add(norm);
    out.push({ text: norm, source });
  };

  if (isCu) {
    for (const entry of NOMINA_SACRA_PREFIXES) {
      if (entry.keys.some((k) => skel.startsWith(k) || k.startsWith(skel)) && skel.length >= 2) {
        for (const form of entry.forms) {
          pushItem(matchPrefixCase(form, trimmed), "nomina");
          if (out.length >= limit) return out;
        }
      }
    }
  }

  for (const lexWord of bookLexicon) {
    if (!lexWord) continue;
    const lexSkel = historicalSkeleton(lexWord);
    if (lexSkel.startsWith(skel) && lexWord !== trimmed) {
      pushItem(matchPrefixCase(lexWord, trimmed), "book");
      if (out.length >= limit) return out;
    }
  }

  if (isSlavonicProfile(scriptProfile) && trimmed.length <= 2) {
    const lower = trimmed.toLowerCase();
    const exp = LETTER_EXPANSIONS[lower] ?? LETTER_EXPANSIONS[skel];
    if (exp) {
      for (const ch of exp) {
        pushItem(matchPrefixCase(ch, trimmed), "letter");
        if (out.length >= limit) return out;
      }
    }
  }

  return out.slice(0, limit);
}
