import type { LangCode } from "./types";

export type ErrorContext =
  | "project"
  | "saveLine"
  | "segment"
  | "recognize"
  | "vlm"
  | "export"
  | "upload"
  | "uploadModel"
  | "importKraken"
  | "import"
  | "geometry"
  | "addLine"
  | "deleteLine"
  | "deletePages"
  | "splitLine"
  | "mergeLine"
  | "reorderLine"
  | "regionType"
  | "verifyPage"
  | "settings"
  | "reindex"
  | "replace"
  | "installModel"
  | "structure"
  | "clusters"
  | "accuracy";

interface ValidationFieldError {
  loc?: unknown;
  msg?: unknown;
  field?: unknown;
  message?: unknown;
}

function isNetworkFailure(raw: string): boolean {
  const low = raw.toLowerCase();
  return (
    low.includes("failed to fetch") ||
    low.includes("networkerror") ||
    low.includes("load failed") ||
    low.includes("err_connection_refused") ||
    low.includes("network request failed")
  );
}

function formatDetailPayload(payload: unknown): string {
  if (!payload) return "";
  if (typeof payload === "string") return payload.trim();
  if (Array.isArray(payload)) {
    const parts = payload
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const obj = item as ValidationFieldError;
          const loc = Array.isArray(obj.loc)
            ? obj.loc.filter((p) => p !== "body").join(".")
            : typeof obj.field === "string"
              ? obj.field
              : "";
          const msg =
            typeof obj.msg === "string"
              ? obj.msg
              : typeof obj.message === "string"
                ? obj.message
                : "";
          if (loc && msg) return `${loc}: ${msg}`;
          if (msg) return msg;
        }
        return "";
      })
      .filter(Boolean);
    return parts.join("; ");
  }
  if (typeof payload === "object") {
    const rec = payload as Record<string, unknown>;
    if ("detail" in rec) {
      return formatDetailPayload(rec.detail);
    }
    if (typeof rec.message === "string") {
      return rec.message.trim();
    }
  }
  return "";
}

function contextFallback(
  lang: LangCode,
  context?: ErrorContext,
  status?: number
): string {
  const ru = lang === "ru";
  switch (context) {
    case "project":
      return ru
        ? "Не удалось загрузить проект Typolith. Проверьте, что локальный сервер запущен и папка проекта открыта."
        : "Failed to load the Typolith project. Check that the local server is running and the project folder is accessible.";
    case "saveLine":
      return ru
        ? "Не удалось сохранить изменения строки. Попробуйте ещё раз или обновите страницу."
        : "Failed to save line changes. Please try again or reload the page.";
    case "segment":
      return ru
        ? "Не удалось разметить строки на странице. Проверьте выбранный движок разметки и скан."
        : "Could not segment lines on this page. Check the selected layout engine and scan image.";
    case "recognize":
      return ru
        ? "Не удалось распознать текст. Убедитесь, что страница размечена на строки и в настройках выбрана рабочая модель."
        : "Could not recognize text. Ensure the page has segmented lines and a working model is selected in Settings.";
    case "vlm":
      return ru
        ? "Не удалось выполнить сверку через внешний сервер VLM. Проверьте адрес сервера и ключ в настройках."
        : "External VLM verification failed. Check the server URL and API key in Settings.";
    case "export":
      return ru
        ? "Не удалось выполнить экспорт. Проверьте, что в проекте есть подходящие страницы или снимите галочку «Только выверенные»."
        : "Export failed. Ensure the project has eligible pages or uncheck 'Only verified'.";
    case "upload":
    case "import":
      return ru
        ? "Не удалось импортировать файлы. Проверьте формат файлов (PNG/JPG/TIFF, PDF, DjVu или ZIP с PAGE XML)."
        : "Import failed. Check the file formats (PNG/JPG/TIFF, PDF, DjVu, or a ZIP bundle with PAGE XML).";
    case "uploadModel":
      return ru
        ? "Не удалось загрузить файлы модели. Для ONNX выберите вместе файл .onnx и его паспорт .typolith-model.json (или ZIP)."
        : "Model upload failed. For ONNX models, select both .onnx and .typolith-model.json files together (or a ZIP archive).";
    case "importKraken":
      return ru
        ? "Не удалось конвертировать чекпоинт Kraken в ONNX. Проверьте формат файла (.mlmodel или .safetensors) и наличие пакетов torch, kraken и onnx."
        : "Could not convert the Kraken checkpoint to ONNX. Check the file format (.mlmodel or .safetensors) and that torch, kraken, and onnx are installed.";
    case "installModel":
      return ru
        ? "Не удалось скачать и установить модель из каталога. Проверьте подключение к интернету."
        : "Failed to download and install the model from the catalog. Check your internet connection.";
    case "geometry":
      return ru
        ? "Не удалось обновить контур или базовую линию строки."
        : "Could not update the line polygon or baseline.";
    case "addLine":
      return ru
        ? "Не удалось добавить строку. Нарисуйте полигон минимум из 3 точек."
        : "Could not add the line. Draw a polygon with at least 3 points.";
    case "deleteLine":
      return ru
        ? "Не удалось удалить строку. Возможно, она уже была удалена — обновите страницу."
        : "Could not delete the line. It may already have been removed — try refreshing the page.";
    case "deletePages":
      return ru
        ? "Не удалось удалить выбранные страницы. Попробуйте обновить список страниц."
        : "Could not delete the selected pages. Try refreshing the page list.";
    case "splitLine":
      return ru
        ? "Не удалось разделить строку. Попробуйте выбрать другую точку разделения или поправить полигон."
        : "Could not split the line. Try adjusting the split position or line polygon.";
    case "mergeLine":
      return ru
        ? "Не удалось объединить строки."
        : "Could not merge lines.";
    case "reorderLine":
      return ru
        ? "Не удалось изменить порядок чтения строки."
        : "Could not change the line reading order.";
    case "regionType":
      return ru
        ? "Не удалось изменить класс области строки."
        : "Could not update the line region class.";
    case "verifyPage":
      return ru
        ? "Не удалось подтвердить строки страницы."
        : "Could not verify lines on this page.";
    case "settings":
      return ru
        ? "Не удалось сохранить настройки проекта. Проверьте корректность введённых значений."
        : "Could not save project settings. Check that all entered values are valid.";
    case "reindex":
      return ru
        ? "Не удалось переиндексировать проект. Проверьте права доступа к папке проекта."
        : "Could not reindex the project. Check read/write permissions for the project folder.";
    case "replace":
      return ru
        ? "Не удалось выполнить поиск и замену по тексту."
        : "Search and replace failed.";
    case "structure":
      return ru
        ? "Не удалось выполнить анализ структуры или стилей. Проверьте, что в проекте есть распознанные строки."
        : "Structure or style analysis failed. Make sure the project has recognized lines.";
    case "clusters":
      return ru
        ? "Не удалось загрузить или применить кластеры слов."
        : "Could not load or apply word clusters.";
    case "accuracy":
      return ru
        ? "Не удалось рассчитать точность. Проверьте выбранную страницу, модель и формат эталона."
        : "Accuracy evaluation failed. Check the selected page, model, and reference format.";
    default:
      if (status === 404) {
        return ru
          ? "Запрошенный объект (страница, строка или файл) не найден. Попробуйте обновить страницу."
          : "The requested item (page, line, or file) was not found. Try refreshing the page.";
      }
      if (status && status >= 500) {
        return ru
          ? "Произошла внутренняя ошибка локального сервера Typolith. Проверьте окно терминала, где запущен сервер."
          : "An internal error occurred on the local Typolith server. Check the terminal where the server is running.";
      }
      return ru
        ? "Операция не выполнена из-за некорректных данных или состояния страницы."
        : "The operation could not be completed due to invalid input or page state.";
  }
}

export function humanizeErrorMessage(
  raw: string,
  lang: LangCode,
  status?: number,
  context?: ErrorContext
): string {
  const cleaned = raw.replace(/^[\'"]+|[\'"]+$/g, "").trim();
  const low = cleaned.toLowerCase();
  const ru = lang === "ru";

  if (!cleaned || /^http\s+\d+$/i.test(cleaned) || /^error\s*\(\d+\)$/i.test(cleaned)) {
    return contextFallback(lang, context, status);
  }

  if (isNetworkFailure(cleaned)) {
    return ru
      ? "Нет связи с локальным сервером Typolith. Проверьте, что программа запущена в терминале, и обновите вкладку."
      : "Cannot reach the local Typolith server. Make sure it is running and reload the page.";
  }

  if (status === 405 || low === "method not allowed" || low.includes("method not allowed")) {
    return ru
      ? "Локальный сервер Typolith запущен со старой версией и не поддерживает это действие. Остановите сервер в терминале (Ctrl+C), запустите его заново и обновите вкладку."
      : "The running local Typolith server is on an older version and does not support this action. Stop the server in your terminal (Ctrl+C), restart it, and reload this tab.";
  }

  // 1. Segmentation & lines state
  if (low.includes("overwrite_verified") || low.includes("contains verified lines")) {
    return ru
      ? "На странице уже есть выверенные строки — защита не даёт стереть вашу работу. Чтобы переразметить страницу заново, включите опцию перезаписи выверенных строк или сначала снимите подтверждение."
      : "This page already has verified lines, so re-segmentation is blocked to protect your edits. Enable overwrite for verified lines or unverify them first.";
  }
  if (low.includes("has no segmented lines") || low.includes("run segment first")) {
    return ru
      ? "На этой странице ещё не размечены строки. Сначала нажмите «Сегментация» на верхней панели."
      : "This page has no segmented lines yet. Click 'Segment' in the top bar first.";
  }
  if (low.includes("has no lines") || low.includes("run segment/ocr first")) {
    return ru
      ? "На странице нет ни одной строки. Сначала запустите «Сегментация» или нарисуйте строку на холсте."
      : "This page has no lines yet. Run 'Segment' or draw a line on the canvas first.";
  }

  // 2. Installed engines & optional Python libraries
  if (low.includes("kraken is not installed") || low.includes("kraken cli failed") || low.includes("failed to find kraken")) {
    return ru
      ? "Движок Kraken не установлен в текущем окружении Python. Используйте встроенный движок «Projection» или «Typolith-Layout (ONNX)»."
      : "Kraken is not installed in this Python environment. Choose the built-in 'Projection' or 'Typolith-Layout (ONNX)' engine instead.";
  }
  if (low.includes("onnxruntime is not installed")) {
    return ru
      ? "Не установлен пакет onnxruntime для запуска ONNX-моделей. Установите пакеты командой `pip install 'typolith[onnx]'`."
      : "The onnxruntime package is not installed. Install it with `pip install 'typolith[onnx]'`.";
  }
  if (low.includes("typolith-layout onnx") || (low.includes("layout") && low.includes("model") && low.includes("not found"))) {
    return ru
      ? "Файл модели разметки Typolith-Layout (ONNX) не найден на диске. Выберите «Автовыбор» или «Projection (встроенный)»."
      : "The Typolith-Layout (ONNX) model file was not found on disk. Switch the layout engine to 'Auto' or 'Projection (built-in)'.";
  }
  if (low.includes("pymupdf and pikepdf are required")) {
    return ru
      ? "Для экспорта в PDF нужны библиотеки PyMuPDF и pikepdf. Установите их командой `pip install 'typolith[pdf]'`."
      : "PyMuPDF and pikepdf are required for PDF export. Install them with `pip install 'typolith[pdf]'`.";
  }
  if (low.includes("python-docx is not installed")) {
    return ru
      ? "Для экспорта в Word (.docx) нужна библиотека python-docx. Установите её командой `pip install 'typolith[docx]'`."
      : "python-docx is required for Word (.docx) export. Install it with `pip install 'typolith[docx]'`.";
  }
  if (low.includes("preferred font not found")) {
    return ru
      ? "Не найден шрифт для генерации PDF. Проверьте настройки шрифта или выберите экспорт в другой формат (например, HTML-читалка или DOCX)."
      : "The font required for PDF generation was not found. Check font configuration or use another export format (such as HTML Reader or DOCX).";
  }

  // 3. Models & VLM
  if (low.includes("not among installed local models")) {
    return ru
      ? "Выбранная модель не найдена среди установленных в проекте или общей папке models/. Откройте Настройки и выберите или загрузите модель заново."
      : "The selected model is not among installed local models. Open Settings and choose or upload a valid model.";
  }
  if (low.includes("onnx model not found")) {
    return ru
      ? "Файл ONNX-модели не найден по указанному пути. Откройте Настройки и проверьте список моделей."
      : "The ONNX model file was not found. Open Settings to select or install a valid model.";
  }
  if (low.includes("onnx model metadata not found")) {
    return ru
      ? "Рядом с ONNX-моделью отсутствует обязательный файл паспорта (.typolith-model.json). Загрузите оба файла вместе через Настройки."
      : "The required sidecar metadata file (.typolith-model.json) is missing next to this ONNX model. Upload both files together in Settings.";
  }
  if (low.includes("kraken model weights not found")) {
    return ru
      ? "Файл весов модели Kraken (.mlmodel) не найден на диске. Проверьте путь к модели в Настройках."
      : "The Kraken weights file (.mlmodel) was not found on disk. Check the model path in Settings.";
  }
  if (low.includes("requires sidecar")) {
    return ru
      ? "Для ONNX-модели нужен парный файл паспорта (.typolith-model.json, sidecar). Выберите оба файла одновременно или упакуйте их в ZIP."
      : "ONNX models require a paired sidecar metadata file (.typolith-model.json). Select both files together or upload them as a ZIP archive.";
  }
  if (low.includes("secondary optical model must differ")) {
    return ru
      ? "Вторая модель для сверки должна отличаться от основной. Выберите другую модель или отключите сверку двух моделей."
      : "The secondary optical model must differ from the primary model. Pick a different model or turn off dual-model arbitration.";
  }
  if (low.includes("not yet available for download")) {
    return ru
      ? "Эта модель пока помечена в каталоге как ожидаемая и ещё недоступна для скачивания."
      : "This catalog model is marked as coming soon and is not yet available for download.";
  }
  if (low.includes("no downloadable files") || low.includes("no download mirrors")) {
    return ru
      ? "У этой модели в каталоге не указаны ссылки для скачивания. Загрузите файл модели с компьютера в Настройках."
      : "No download mirrors are configured for this catalog entry. Upload the model files from your computer in Settings.";
  }
  if (low.includes("unsupported model file") || low.includes("no supported model files")) {
    return ru
      ? "Неподдерживаемый файл модели. Загрузите пару (.onnx + .typolith-model.json), .zip архив, .safetensors или .mlmodel."
      : "Unsupported model file. Upload an (.onnx + .typolith-model.json) pair, a .zip archive, .safetensors, or .mlmodel.";
  }
  if (low.includes("invalid model metadata")) {
    return ru
      ? "Файл паспорта модели (.typolith-model.json) повреждён или имеет неверную структуру JSON."
      : "The model metadata file (.typolith-model.json) is corrupted or has invalid JSON syntax.";
  }
  if (low.includes("not found in registry")) {
    return ru
      ? "Указанная модель не найдена в каталоге моделей."
      : "The requested model was not found in the model registry.";
  }
  if (low.includes("vlm server unreachable")) {
    return ru
      ? "Не удалось подключиться к серверу VLM. Убедитесь, что локальный или удалённый VLM-сервер запущен и в Настройках указан правильный адрес (Base URL)."
      : "Could not connect to the VLM server. Make sure the VLM server is running and the Base URL in Settings is correct.";
  }
  if (low.includes("vlm request timed out")) {
    return ru
      ? "Сервер VLM слишком долго не отвечает. Проверьте его нагрузку или уменьшите число спорных строк на странице."
      : "The VLM server timed out while processing the request. Check the server load or try again.";
  }
  if (low.includes("vlm server returned http 401") || low.includes("vlm server returned http 403")) {
    return ru
      ? "Сервер VLM отклонил авторизацию (HTTP 401/403). Проверьте правильность API-ключа в настройках сверки VLM."
      : "The VLM server rejected authentication (HTTP 401/403). Check your API key in VLM settings.";
  }
  if (low.includes("vlm server returned http 404")) {
    return ru
      ? "На сервере VLM не найден адрес запроса или указанная модель (HTTP 404). Проверьте Base URL (обычно оканчивается на /v1) и имя модели."
      : "Endpoint or model not found on the VLM server (HTTP 404). Check the Base URL (usually ending in /v1) and model name.";
  }
  if (low.includes("vlm server returned http") || low.includes("vlm connection error")) {
    return ru
      ? "Ошибка при обращении к серверу VLM. Проверьте адрес, ключ доступа и журнал работы самого сервера VLM."
      : "The VLM server returned an error. Check the endpoint URL, API key, and server logs.";
  }
  if (low.includes("did not include any choices")) {
    return ru
      ? "Сервер VLM вернул пустой ответ без вариантов распознавания. Проверьте совместимость выбранной модели с OpenAI Vision API."
      : "The VLM server returned an empty response with no completion choices. Verify the model supports image inputs.";
  }

  // 4. Export & train bundle
  if (low.includes("no pages to export")) {
    return ru
      ? "Нечего экспортировать: ни на одной из выбранных страниц нет готового текста. Если включена галочка «Только выверенные» — сначала подтвердите строки или снимите её."
      : "Nothing to export: none of the selected pages contain text yet. If 'Only verified' is checked, verify lines first or uncheck that option.";
  }
  if (low.includes("no eligible lines found for training bundle")) {
    return ru
      ? "В проекте пока нет подходящих строк для пакета обучения. Выверьте хотя бы несколько строк (статус «Выверено») или отключите фильтр «Только выверенные»."
      : "No eligible lines were found for the training bundle. Verify at least a few lines first or uncheck 'Only verified'.";
  }
  if (low.includes("unsupported export format")) {
    return ru
      ? "Выбран неподдерживаемый формат экспорта."
      : "The selected export format is not supported.";
  }
  if (low.includes("unsupported paper tone")) {
    return ru
      ? "Неизвестный тон бумаги для макета. Выберите «Тёплая» или «Белая»."
      : "Unsupported paper tone. Choose 'Warm' or 'White'.";
  }

  // 5. Line geometry, split, merge, reorder
  if (low.includes("already first in reading order")) {
    return ru
      ? "Эта строка уже стоит самой первой в порядке чтения на странице — выше поднять нельзя."
      : "This line is already first in reading order on the page and cannot be moved up.";
  }
  if (low.includes("already last in reading order")) {
    return ru
      ? "Эта строка уже стоит последней в порядке чтения на странице — ниже опустить нельзя."
      : "This line is already last in reading order on the page and cannot be moved down.";
  }
  if (low.includes("no next line on page to merge with")) {
    return ru
      ? "После этой строки больше нет следующей строки на странице — не с чем объединять."
      : "There is no following line on this page to merge with.";
  }
  if (low.includes("cannot merge a line with itself")) {
    return ru
      ? "Нельзя объединить строку саму с собой — выберите другую соседнюю строку."
      : "Cannot merge a line with itself. Pick a different target line.";
  }
  if (low.includes("too short vertically to split")) {
    return ru
      ? "Строка слишком низкая по высоте — её нельзя разделить по горизонтали."
      : "This line is too short vertically to be split horizontally.";
  }
  if (low.includes("too narrow horizontally to split")) {
    return ru
      ? "Строка слишком узкая по ширине — её нельзя разделить по вертикали на две части."
      : "This line is too narrow horizontally to be split vertically.";
  }
  if (low.includes("outside valid vertical range") || low.includes("outside valid horizontal range")) {
    return ru
      ? "Позиция разреза находится слишком близко к краю строки — отступите немного ближе к середине."
      : "The split position is too close to the edge of the line. Try placing it closer to the middle.";
  }
  if (low.includes("has no geometry to split")) {
    return ru
      ? "У этой строки нет координат полигона на скане, поэтому её нельзя разделить."
      : "This line has no scan polygon coordinates and cannot be split.";
  }
  if (low.includes("polygon must contain at least 3 points")) {
    return ru
      ? "Полигон строки должен состоять минимум из 3 точек. Нарисуйте более полную рамку вокруг строки."
      : "A line polygon must contain at least 3 points.";
  }
  if (low.includes("baseline must contain at least 2 points")) {
    return ru
      ? "Базовая линия строки должна содержать минимум 2 точки."
      : "A line baseline must contain at least 2 points.";
  }

  // 6. Search / replace / clusters / lexicon / eval
  if (low.includes("search pattern cannot be empty") || low.includes("source word cannot be empty")) {
    return ru
      ? "Введите текст или слово для поиска — пустой запрос не допускается."
      : "Enter a word or search pattern — an empty query is not allowed.";
  }
  if (low.includes("invalid regex pattern")) {
    return ru
      ? "Ошибка в синтаксисе регулярного выражения. Проверьте незакрытые скобки, кавычки или отключите галочку «Регулярное выражение»."
      : "Invalid regular expression syntax. Check unclosed brackets or turn off the 'Regex' option.";
  }
  if (low.includes("invalid replacement template")) {
    return ru
      ? "Неверный шаблон замены (например, ссылка на несуществующую группу \\1). Проверьте строку «Заменить на»."
      : "Invalid replacement template (for example, an invalid group reference). Check the 'Replace with' field.";
  }
  if (low.includes("reference text is empty")) {
    return ru
      ? "Вставьте эталонный текст или загрузите файл эталона перед запуском расчёта точности."
      : "Paste reference text or upload a reference file before running accuracy evaluation.";
  }
  if (low.includes("reference page xml contains no text lines")) {
    return ru
      ? "В загруженном файле PAGE XML не найдено ни одной строки с текстом."
      : "The uploaded reference PAGE XML file contains no text lines.";
  }
  if (low.includes("no tsv line ids matched")) {
    return ru
      ? "Идентификаторы строк из загруженного TSV не совпали со строками текущей страницы."
      : "No line IDs in the TSV matched the lines on the current page.";
  }
  if (low.includes("reference contains no lines")) {
    return ru
      ? "Эталонный текст не содержит ни одной непустой строки."
      : "The reference text contains no non-empty lines.";
  }
  if (low.includes("page_id is required")) {
    return ru
      ? "Сначала откройте нужную страницу, чтобы выполнить действие для текущей страницы."
      : "Select a page first to run this action for the current page.";
  }

  // 7. Import / ZIP / missing files / validation
  if (low.includes("no files uploaded")) {
    return ru
      ? "Не выбрано ни одного файла для загрузки."
      : "No files were selected for upload.";
  }
  if (low.includes("invalid zip archive")) {
    return ru
      ? "ZIP-архив повреждён или не является корректным ZIP-файлом."
      : "The ZIP archive is corrupted or not a valid ZIP file.";
  }
  if (low.includes("unsafe path in zip")) {
    return ru
      ? "Архив содержит небезопасный путь к файлу и был отклонён."
      : "The archive contains an unsafe file path and was rejected.";
  }
  if (low.includes("unsupported import format")) {
    return ru
      ? "Неподдерживаемый формат файла для импорта. Поддерживаются PNG, JPG, TIFF, PDF, DjVu и ZIP-архивы (в том числе выгрузки Transkribus)."
      : "Unsupported import file format. Supported formats: PNG, JPG, TIFF, PDF, DjVu, and ZIP bundles (including Transkribus exports).";
  }
  if (
    low.includes("no images or page xml pairs") ||
    low.includes("no matching (image + page xml)") ||
    low.includes("no page xml files found")
  ) {
    return ru
      ? "В архиве не найдены подходящие сканы страниц или пары «скан + PAGE XML»."
      : "No valid page images or matching (image + PAGE XML) pairs were found in the archive.";
  }
  if (low.includes("import source not found") || low.includes("bundle source not found")) {
    return ru
      ? "Указанный файл или папка для импорта не найдены. Проверьте точный путь к источнику."
      : "The specified import file or folder was not found. Check the path and try again.";
  }
  if (low.includes("not a typolith project")) {
    return ru
      ? "Рабочая папка не содержит проект Typolith (не найден файл project.json)."
      : "The active folder is not a Typolith project (project.json is missing).";
  }
  if (low.includes("project name cannot be empty")) {
    return ru
      ? "Название проекта не может быть пустым — введите хотя бы один символ."
      : "The project name cannot be empty. Enter at least one character.";
  }
  if (low.includes("raise_top_px must be between")) {
    return ru
      ? "Отступ верхней границы строк должен быть числом от 0 до 200 пикселей."
      : "Top padding (raise_top_px) must be between 0 and 200 pixels.";
  }
  if (low.includes("unknown page_id")) {
    return ru
      ? "Указанная страница не найдена в проекте. Возможно, проект был обновлён — перезагрузите список страниц."
      : "This page was not found in the project. Try refreshing the page list.";
  }
  if (low.includes("not found on page")) {
    return ru
      ? "Выбранная строка не найдена на этой странице (возможно, она уже была удалена или объединена)."
      : "The selected line was not found on this page (it may have been deleted or merged).";
  }
  if (low.includes("image file missing") || low.includes("missing page image")) {
    return ru
      ? "Файл изображения (скана) этой страницы отсутствует в папке проекта."
      : "The scan image file for this page is missing from the project folder.";
  }
  if (low.includes("missing page xml file")) {
    return ru
      ? "Файл разметки PAGE XML для этой страницы отсутствует или был перемещён."
      : "The PAGE XML annotation file for this page is missing from the project folder.";
  }
  if (low.includes("val_ratio must be between")) {
    return ru
      ? "Доля проверочной выборки должна быть больше 0 и меньше 0.8."
      : "Validation split ratio must be between 0.0 and 0.8.";
  }
  if (low.includes("requires optional dependencies (torch, kraken, onnx)") || low.includes("exporting kraken models to onnx requires")) {
    return ru
      ? "Для конвертации моделей Kraken в ONNX нужны дополнительные пакеты PyTorch, kraken и onnx (`pip install torch kraken onnx`)."
      : "Converting Kraken checkpoints to ONNX requires optional packages torch, kraken, and onnx (`pip install torch kraken onnx`).";
  }
  if (low.includes("already exists") && context === "importKraken") {
    return ru
      ? "Модель с таким именем уже существует. Включите галочку «Перезаписать существующую» или задайте другое имя."
      : "A model with this name already exists. Enable 'Overwrite existing' or choose a different name.";
  }
  if (low.includes("greater than or equal to") || low.includes("less than or equal to") || status === 422) {
    return ru
      ? `Проверьте заполненные поля и параметры (${cleaned}).`
      : `Please check the entered fields and parameters (${cleaned}).`;
  }

  return cleaned;
}

export async function extractApiError(
  res: Response,
  lang: LangCode,
  context?: ErrorContext
): Promise<Error> {
  let raw = "";
  const ctype = res.headers.get("content-type") || "";
  try {
    if (ctype.includes("application/json")) {
      const json = await res.json();
      raw = formatDetailPayload(json);
    } else {
      const txt = (await res.text()).trim();
      if (txt.startsWith("{") || txt.startsWith("[")) {
        try {
          raw = formatDetailPayload(JSON.parse(txt));
        } catch {
          raw = txt;
        }
      } else {
        raw = txt;
      }
    }
  } catch {
    raw = "";
  }
  return new Error(humanizeErrorMessage(raw, lang, res.status, context));
}

export function formatUserError(
  err: unknown,
  lang: LangCode,
  context?: ErrorContext
): string {
  if (err instanceof SyntaxError) {
    return contextFallback(lang, context, 500);
  }
  const raw = err instanceof Error ? err.message : String(err ?? "");
  return humanizeErrorMessage(raw, lang, undefined, context);
}
