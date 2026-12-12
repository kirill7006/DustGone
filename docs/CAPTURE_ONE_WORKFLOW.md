# Capture One + DustGone: Non-Destructive 16-Bit TIFF Workflow

> **English Summary:** DustGone integrates with Capture One via a **strictly non-destructive 16-bit RGB TIFF round-trip** (`Edit With -> DustGone.app`, a dedicated `16-bit TIFF` Process Recipe, or batch folder processing with `dustgone batch`). Capture One catalogs (`.cocatalog`), sessions (`.cosessiondb`), and camera RAW originals (`.CR3`, `.NEF`, `.ARW`, `.IIQ`, `.RAF`, `.DNG`) are never touched. DustGone enforces an overwrite guard (`cannotOverwriteSource`), preserves embedded ICC profiles (sRGB, Display P3, Adobe RGB 1998, ProPhoto/ROMM RGB) and EXIF/TIFF/IPTC/XMP metadata, normalizes EXIF orientation cleanly, and leaves every pixel outside defect masks **100% bit-for-bit identical**.

---

## 1. Принцип неразрушающей работы (Non-Destructive Architecture)

При каталожной и предметной фотосъёмке (пластик, глянец, анодированный и шлифованный металл, 3D-печать) критично не повредить исходный RAW-архив, тональные переходы в глубоких тенях/бликах и встроенный цветовой профиль.

DustGone построен вокруг следующих гарантий:

1. **RAW-оригиналы и каталоги Capture One никогда не изменяются.** DustGone работает только с растровыми экспортами (рекомендуется **16-bit RGB TIFF**, без сжатия или со сжатием **LZW**).
2. **Жёсткая защита от перезаписи исходника (`cannotOverwriteSource`).** `PrecisionImageIO` нормализует оба пути (с разрешением симлинков) и выбрасывает ошибку, если путь экспорта совпадает с входным файлом.
3. **Сквозная точность 16 бит (48 bpp RGB / 64 bpp RGBA).** Декодирование и экспорт идут напрямую через `ImageIO`/`CGImage` без промежуточного квантования в 8 бит. Внутри масок дефектов алгоритмы работают в `Float32 [0..1]`.
4. **Побитовая неизменность фона.** Все пиксели вне растушёванной маски дефекта (`featherAlpha == 0`) остаются **100% побитово идентичными** исходному 16-битному TIFF.
5. **Сохранение цвета и метаданных.** Встроенный ICC-профиль (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto RGB`) и словари EXIF/TIFF/IPTC/XMP переносятся в выходной файл; EXIF-ориентация приводится к `1` (upright) с биективным поворотом пикселей на загрузке.

---

## 2. Сценарий A: Одиночная ретушь через «Edit With → DustGone.app»

Подходит, когда нужно быстро почистить выбранный кадр или несколько вариантов прямо из Capture One.

### Шаг 1. Подготовка параметров «Edit With» в Capture One

1. Выберите один или несколько кадров (вариантов) в Capture One.
2. Откройте **Image → Edit With → Other…** (или правый клик по кадру → **Edit With → Other…**).
3. Укажите `/Applications/DustGone.app` (после установки в `/Applications`).
   - В дальнейшем пункт **DustGone.app** появится в меню **Edit With** автоматически.

### Шаг 2. Настройки диалога Edit With в Capture One

Установите параметры экспорта варианта перед передачей в DustGone:

| Параметр Capture One | Рекомендуемое значение | Почему |
| :--- | :--- | :--- |
| **Format** | `TIFF` | Максимальное 16-битное качество без потерь |
| **Bit Depth** | `16 bit` | Сохраняет плавные градиенты и глубокие тени |
| **Compression** | `LZW` (или `Uncompressed`) | Без потерь; `LZW` экономит место на диске |
| **ICC Profile** | `Adobe RGB (1998)`, `Display P3`, `ProPhoto RGB` или `Embed Camera Profile` | Должен совпадать с вашим рабочим профилем; DustGone сохранит профиль байт-в-байт |
| **Resolution / Scale** | `Fixed 100%` (исходное разрешение) | Не масштабируйте кадр до чистки пыли |
| **Metadata** | Включить всё (`Copyright`, `Keywords`, `EXIF`, `IPTC`, `XMP`) | Все метаданные перенесутся в очищенный TIFF |

### Шаг 3. Обработка и сохранение результата

1. Нажмите **Edit Variant** — Capture One создаст рабочий 16-битный TIFF-вариант и передаст его в DustGone (RAW-файл останется нетронутым).
2. Выберите подходящий профиль материала (см. таблицу в разделе 4).
3. Так как DustGone запрещает перезапись входного файла на месте, сохраните/экспортируйте очищенный 16-битный TIFF под новым именем (например, `<name>_cleaned.tiff` в папку `Cleaned` или рядом с вариантом) и при необходимости импортируйте или синхронизируйте его в Capture One (через **Synchronize Folder**).

> **Совет для автоматизации Edit With через CLI:** при использовании CLI-инструмента `dustgone` по умолчанию создаётся файл `<stem>_cleaned.tiff` рядом с исходником, если не указан `--out`.

---

## 3. Сценарий B: Process Recipe (16-bit TIFF) для потоковой чистки

Рекомендуемый способ для предметных съёмок партиями (10–200+ кадров): Capture One сам выгружает 16-битные TIFF в папку-приёмник, после чего DustGone чистит всю партию, не затрагивая каталог или сессию.

### Шаг 1. Создайте Process Recipe `DustGone 16-bit TIFF`

В панели **Export / Process Recipes** создайте новый рецепт со следующими настройками:

- **Basic:**
  - **Format:** `TIFF`
  - **Bit Depth:** `16 bit`
  - **Compression:** `LZW` (рекомендуется) или `Uncompressed`
  - **ICC Profile:** выберите ваш стандартный рабочий профиль (например, `Adobe RGB (1998)` или `Display P3`)
  - **Scale:** `Fixed` → `100 %` (без ресайза)
  - **Open With:** `None` (если запускаете пакетную обработку через DustGone)
- **File:**
  - **Root Folder:** папка экспорта вне каталога RAW, например `.../Session/Output/01_To_Clean`
  - **Sub Name / Naming:** `[Image Name]` (чтобы имена были чистыми и предсказуемыми)
- **Adjustments:**
  - Оставьте цветокоррекцию, баланс белого, коррекцию оптики и профили объектива из Capture One.
  - Отключите встроенный **Spot Removal** в Capture One, если удаление пыли и ворсинок делегируется DustGone (это исключит двойную обработку).
  - Рекомендуется отложить финальное **Output Sharpening** на этап после возврата очищенных TIFF (или использовать умеренный шарпинг только для web-ресайза).
- **Metadata:**
  - Включите передачу `Ratings`, `Color Tags`, `Keywords`, `Copyright`, `GPS / EXIF`, `IPTC` и `XMP`.

### Шаг 2. Экспортируйте и запустите пакетную чистку

1. Выберите нужные кадры в Capture One и нажмите **Process (⌘D)**.
2. Запустите пакетную обработку DustGone на выгруженной папке, указав отдельную папку назначения:

```bash
dustgone batch ./01_To_Clean \
  --out-dir ./02_Cleaned_TIFF \
  --profile mattePlastic \
  --mode automatic \
  --format tiff-lzw
```

3. Каждый обработанный файл будет сохранён как `<имя>_cleaned.tiff` в `02_Cleaned_TIFF` с тем же 16-битным профилем ICC и полными метаданными.
4. Импортируйте `02_Cleaned_TIFF` обратно в Capture One (или используйте папку как **Hot Folder** / **Synchronize**) для финальной цветопробы и публикации (JPEG/WebP).

---

## 4. Сценарий C: Пакетный Watch-Folder (Hot Folder) без изменения каталогов

Если студийный процесс требует автоматической чистки сразу после нажатия **Process (⌘D)** в Capture One, организуйте две раздельные директории:

- `01_To_Clean/` — сюда пишет Process Recipe Capture One.
- `02_Cleaned_TIFF/` — сюда DustGone записывает готовые 16-битные TIFF.

### Вариант 1: Повторный запуск `dustgone batch` (просто и безопасно)

```bash
dustgone batch /path/to/Shoot/01_To_Clean \
  --out-dir /path/to/Shoot/02_Cleaned_TIFF \
  --profile brushedMetal \
  --mode automatic \
  --format tiff-lzw \
  --json
```

Опциональные флаги:
- `--allow-ml` — задействовать установленный опциональный Core ML модуль `LaMaFP32.mlmodelc` для крупных/сложных дефектов (модель автоматически выгружается из памяти после завершения батча).
- `--concurrency <N>` — ограничить число одновременных задач (по умолчанию `ResourceGovernor` автоматически снижает параллелизм при потреблении памяти > 2.5 GiB или нагреве macOS `.serious`/`.critical`).
- `--dry-run` — анализ всей папки без записи выходных файлов.

### Вариант 2: Автоматический Watcher через `fswatch` (опционально)

Если установлен Homebrew `fswatch`, можно автоматически чистить новые TIFF сразу после завершения записи рецептом Capture One:

```bash
mkdir -p ./01_To_Clean ./02_Cleaned_TIFF

fswatch -0 --event Created --event Renamed ./01_To_Clean | while IFS= read -r -d "" file; do
  case "$file" in
    *.tif|*.tiff|*.TIF|*.TIFF)
      base="$(basename "$file")"
      stem="${base%.*}"
      out="./02_Cleaned_TIFF/${stem}_cleaned.tiff"
      if [ ! -f "$out" ]; then
        dustgone clean "$file" --out "$out" --profile mattePlastic --mode automatic --format tiff-lzw
      fi
      ;;
  esac
done
```

> **Важно:** Не направляйте выходную папку `--out-dir` обратно в `01_To_Clean`, чтобы не зациклить watcher и не нарушить правило разделения исходников и результатов.

---

## 5. Выбор профиля материала (`--profile`) и режима (`--mode`)

Подберите профиль под тип поверхности объекта:

| Профиль (`--profile`) | Когда применять | Ключевые особенности |
| :--- | :--- | :--- |
| `mattePlastic` | Матовый и софт-тач пластик | Сбалансированная чувствительность к пыли и ворсу |
| `glossyPlastic` | Глянцевый пластик, акрил, стекло | Усиленная защита зеркальных бликов (`specularHighlightProtection: 0.85`) |
| `metal` | Анодированный алюминий, гладкий металл | Защита фасок и градиентных бликов на металле |
| `brushedMetal` | Шлифованный / сатинированный металл | Подавление ложных срабатываний вдоль 1D-рисок шлифовки + направленное восстановление (`directional`) |
| `fdmPrint` | 3D-печать (FDM/FFF слои) | Защита периодических слоёв FDM при сохранении поперечных волокон и пыли |
| `complexTexture` | Ткань, карбон, накатка (knurling) | Консервативный порог + частотно-разделённый синтез текстуры (`patchTexture`) |
| `custom` | Пользовательские настройки | Базовые параметры на основе `mattePlastic` |

Режимы (`--mode`):
- `automatic` — автоматически очищает все подтверждённые дефекты (`confirmed`).
- `semiAutomatic` — разделяет дефекты на `confirmed` и `uncertain` для интерактивной проверки перед применением (или используйте `--include-uncertain` в CLI при необходимости).
- `manual` — только ручные маски/штрихи в сессии.

---

## 6. Проверка целостности 16 бит и диагностика

После прогона партии вы можете убедиться в готовности системы и корректности 16-битного экспорта:

```bash
# Проверка Metal GPU, доступной памяти, теплового состояния и статуса LaMa Core ML
dustgone doctor

# Просмотр точных параметров всех профилей
dustgone profiles --json
```

Для побитовой проверки пары «исходный TIFF ↔ очищенный TIFF» (совпадение битности, ICC-профиля, размеров и `0` изменённых пикселей вне маски дефектов) используйте MCP-инструмент `dustgone_verify_16bit` (см. [MCP_CONFIG.md](MCP_CONFIG.md)).

---

## English Quick Reference

1. **Never touch RAWs or `.cocatalog`:** Export 16-bit RGB TIFF (`LZW` or `Uncompressed`) via Capture One **Edit With → DustGone.app** or a dedicated **16-bit TIFF Process Recipe** with **Metadata: Include All** and **ICC Profile** embedded.
2. **Batch CLI:**
   ```bash
   dustgone batch ./01_To_Clean --out-dir ./02_Cleaned_TIFF --profile mattePlastic --mode automatic --format tiff-lzw
   ```
3. **Strict Guarantees:**
   - Refuses to overwrite source files (`PrecisionImageIOError.cannotOverwriteSource`).
   - Preserves 16-bit RGB precision (48-bpp), embedded ICC profiles, and EXIF/TIFF/IPTC/XMP metadata (with upright EXIF orientation normalization).
   - Leaves 100% of pixels outside defect masks bit-for-bit identical.
