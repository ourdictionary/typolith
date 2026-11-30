import { useEffect, useState } from "react";
import type { LangCode } from "../types";

interface GraphemeItem {
  label: string;
  insert: string;
  title: string;
}

const PALETTE_GROUPS: Record<string, GraphemeItem[]> = {
  Титла: [
    { label: "◌҃", insert: "\u0483", title: "Титло (U+0483)" },
    { label: "◌҄", insert: "\u0484", title: "Покрытие / мягкость (U+0484)" },
    { label: "◌҆", insert: "\u0486", title: "Псилия / звательце (U+0486)" },
    { label: "◌҇", insert: "\u0487", title: "Покрытие титла с придыханием (U+0487)" },
    { label: "◌ⷭ", insert: "\u2ded", title: "Выносная С / Слово-титло (U+2DED)" },
    { label: "◌ⷢ", insert: "\u2de2", title: "Выносная Г (U+2DE2)" },
    { label: "◌ⷣ", insert: "\u2de3", title: "Выносная Д / Добро-титло (U+2DE3)" },
    { label: "◌ⷪ", insert: "\u2dea", title: "Выносная О / Он-титло (U+2DEA)" },
    { label: "◌ⷬ", insert: "\u2dec", title: "Выносная Р / Рцы-титло (U+2DEC)" },
    { label: "◌ⷯ", insert: "\u2def", title: "Выносная Х (U+2DEF)" },
    { label: "◌́", insert: "\u0301", title: "Оксия / острое ударение (U+0301)" },
    { label: "◌̀", insert: "\u0300", title: "Вария / тяжкое ударение (U+0300)" },
    { label: "◌̑", insert: "\u0311", title: "Камора / облечённое (U+0311)" },
    { label: "◌̾", insert: "\u033e", title: "Ерок / паерок (U+033E)" },
    { label: "҂", insert: "\u0482", title: "Знак тысячи (U+0482)" },
    { label: "꙳", insert: "\ua673", title: "Звёздочка славянская (U+A673)" },
  ],
  "ЦС буквы": [
    { label: "ѿ", insert: "ѿ", title: "От малая (U+047F)" },
    { label: "Ѿ", insert: "Ѿ", title: "От заглавная (U+047E)" },
    { label: "ꙋ", insert: "ꙋ", title: "Ук малый (U+A64B)" },
    { label: "Ꙋ", insert: "Ꙋ", title: "Ук заглавный (U+A64A)" },
    { label: "ѡ", insert: "ѡ", title: "Омега малая (U+0461)" },
    { label: "Ѡ", insert: "Ѡ", title: "Омега заглавная (U+0460)" },
    { label: "ѻ", insert: "ѻ", title: "О широкое малая (U+047B)" },
    { label: "Ѻ", insert: "Ѻ", title: "О широкое заглавная (U+047A)" },
    { label: "є", insert: "є", title: "Е широкое (U+0454)" },
    { label: "ѧ", insert: "ѧ", title: "Юс малый малая (U+0467)" },
    { label: "Ѧ", insert: "Ѧ", title: "Юс малый заглавная (U+0466)" },
    { label: "ѯ", insert: "ѯ", title: "Кси малая (U+046F)" },
    { label: "ѱ", insert: "ѱ", title: "Пси малая (U+0471)" },
    { label: "ѕ", insert: "ѕ", title: "Зело малая (U+0455)" },
    { label: "ꙁ", insert: "ꙁ", title: "Земля (U+A641)" },
    { label: "ꙗ", insert: "ꙗ", title: "Аз йотированный (U+A657)" },
  ],
  "Дорев.": [
    { label: "ѣ", insert: "ѣ", title: "Ять строчная (U+0463)" },
    { label: "Ѣ", insert: "Ѣ", title: "Ять заглавная (U+0462)" },
    { label: "і", insert: "і", title: "И десятеричное строчное (U+0456)" },
    { label: "І", insert: "І", title: "И десятеричное заглавное (U+0406)" },
    { label: "ї", insert: "ї", title: "Ижеи с точками (U+0457)" },
    { label: "ѳ", insert: "ѳ", title: "Фита строчная (U+0473)" },
    { label: "Ѳ", insert: "Ѳ", title: "Фита заглавная (U+0472)" },
    { label: "ѵ", insert: "ѵ", title: "Ижица строчная (U+0475)" },
    { label: "Ѵ", insert: "Ѵ", title: "Ижица заглавная (U+0474)" },
    { label: "ѷ", insert: "ѷ", title: "Ижица с кендемой (U+0477)" },
    { label: "ъ", insert: "ъ", title: "Ер твёрдый (U+044A)" },
  ],
  "Бел./Ист.": [
    { label: "ў", insert: "ў", title: "У нескладовае строчное (U+045E)" },
    { label: "Ў", insert: "Ў", title: "У нескладовае заглавное (U+040E)" },
    { label: "ґ", insert: "ґ", title: "Г взрывное строчное (U+0491)" },
    { label: "Ґ", insert: "Ґ", title: "Г взрывное заглавное (U+0490)" },
    { label: "і", insert: "і", title: "И десятеричное (U+0456)" },
    { label: "І", insert: "І", title: "И десятеричное заглавное (U+0406)" },
    { label: "ї", insert: "ї", title: "Ї (U+0457)" },
    { label: "є", insert: "є", title: "Є (U+0454)" },
    { label: "ѣ", insert: "ѣ", title: "Ять строчная (U+0463)" },
    { label: "Ѣ", insert: "Ѣ", title: "Ять заглавная (U+0462)" },
    { label: "ꙋ", insert: "ꙋ", title: "Ук (U+A64B)" },
    { label: "ѿ", insert: "ѿ", title: "От (U+047F)" },
    { label: "ѡ", insert: "ѡ", title: "Омега (U+0461)" },
    { label: "ѧ", insert: "ѧ", title: "Юс малый (U+0467)" },
    { label: "ꙗ", insert: "ꙗ", title: "Аз йотированный (U+A657)" },
    { label: "ѯ", insert: "ѯ", title: "Кси (U+046F)" },
    { label: "ѳ", insert: "ѳ", title: "Фита (U+0473)" },
    { label: "ѵ", insert: "ѵ", title: "Ижица (U+0475)" },
    { label: "ˢ", insert: "\u02e2", title: "Выносное ˢ (U+02E2)" },
    { label: "◌҃", insert: "\u0483", title: "Титло (U+0483)" },
    { label: "◌ⷭ", insert: "\u2ded", title: "Выносная С (U+2DED)" },
    { label: "◌́", insert: "\u0301", title: "Ударение (U+0301)" },
    { label: "ł", insert: "ł", title: "L со штрихом (U+0142)" },
    { label: "◊", insert: "◊", title: "Ромб / разделитель (U+25CA)" },
  ],
  "Греч.": [
    { label: "ἀ", insert: "ἀ", title: "Альфа с тонким придыханием (U+1F00)" },
    { label: "ἁ", insert: "ἁ", title: "Альфа с густым придыханием (U+1F01)" },
    { label: "ἐ", insert: "ἐ", title: "Эпсилон с тонким (U+1F10)" },
    { label: "ἡ", insert: "ἡ", title: "Эта с густым (U+1F21)" },
    { label: "ῖ", insert: "ῖ", title: "Йота с облечённым (U+1FD6)" },
    { label: "ῦ", insert: "ῦ", title: "Ипсилон с облечённым (U+1FE6)" },
    { label: "ῶ", insert: "ῶ", title: "Омега с облечённым (U+1FF6)" },
    { label: "ῥ", insert: "ῥ", title: "Ро с густым придыханием (U+1FE5)" },
    { label: "ϑ", insert: "ϑ", title: "Тета курсивная (U+03D1)" },
    { label: "ς", insert: "ς", title: "Сигма конечная (U+03C2)" },
    { label: "◌̔", insert: "\u0314", title: "Дасия / густое придыхание (U+0314)" },
    { label: "◌̓", insert: "\u0313", title: "Псили / тонкое придыхание (U+0313)" },
    { label: "◌͂", insert: "\u0342", title: "Периспомена (U+0342)" },
    { label: "◌ͅ", insert: "\u0345", title: "Подписная йота (U+0345)" },
  ],
};

const TABS = Object.keys(PALETTE_GROUPS);

const TAB_LABELS_EN: Record<string, string> = {
  Титла: "Titlos",
  "ЦС буквы": "Slavonic",
  "Дорев.": "Pre-1918",
  "Бел./Ист.": "Bel./Hist.",
  "Греч.": "Greek",
};

function defaultTabForProfile(profile?: string): string {
  if (profile === "polytonic") return "Греч.";
  if (profile === "pre-1918") return "Дорев.";
  if (profile === "belarusian-hist") return "Бел./Ист.";
  return "Титла";
}

interface GraphemePaletteProps {
  scriptProfile?: string;
  lang?: LangCode;
  onInsert: (snippet: string) => void;
}

export function GraphemePalette({ scriptProfile, lang = "ru", onInsert }: GraphemePaletteProps) {
  const [activeTab, setActiveTab] = useState<string>(() => defaultTabForProfile(scriptProfile));

  useEffect(() => {
    setActiveTab(defaultTabForProfile(scriptProfile));
  }, [scriptProfile]);

  const items = PALETTE_GROUPS[activeTab] ?? [];

  return (
    <div className="grapheme-palette">
      <div className="palette-tabs">
        {TABS.map((tab) => (
          <button
            key={tab}
            type="button"
            className={tab === activeTab ? "palette-tab active" : "palette-tab"}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => setActiveTab(tab)}
          >
            {lang === "en" ? (TAB_LABELS_EN[tab] ?? tab) : tab}
          </button>
        ))}
      </div>
      <div className="palette-grid">
        {items.map((item) => (
          <button
            key={`${activeTab}-${item.title}`}
            type="button"
            className="glyph-btn"
            title={item.title}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => onInsert(item.insert)}
          >
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
}
