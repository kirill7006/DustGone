<div align="center">

<img src="docs/assets/dustgone_banner_ru.png" alt="DustGone — Нативное 16-битное удаление пыли, волосков и пятен для macOS" width="100%">

<p>
  <a href="README.md">English (README.md)</a> &nbsp;|&nbsp; <strong>Русский</strong>
</p>

<p>
  <a href="#быстрый-старт"><img src="docs/assets/btn_download_ru.png" alt="Скачать и установить" height="36"></a>
  &nbsp;&nbsp;
  <a href="#примеры-до--после-в-авторежиме"><img src="docs/assets/btn_examples_ru.png" alt="До / После" height="36"></a>
</p>

[![Latest Release](https://img.shields.io/github/v/release/kirill7006/DustGone?color=0A84FF&label=Release)](https://github.com/kirill7006/DustGone/releases/latest)
[![macOS CI](https://github.com/kirill7006/DustGone/actions/workflows/macos-ci.yml/badge.svg)](https://github.com/kirill7006/DustGone/actions/workflows/macos-ci.yml)
[![Статус: Экспериментальный](https://img.shields.io/badge/Status-Experimental-D97706)](#экспериментальный-проект-и-идеи-для-улучшений)
[![Платформа: macOS 15+ Apple Silicon](https://img.shields.io/badge/Platform-macOS%2015%2B%20Apple%20Silicon-0A84FF)](#системные-требования)
[![Swift 6](https://img.shields.io/badge/Swift-6.0%2B-F05138)](#2-сборка-из-исходников)
[![Лицензия кода: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue)](LICENSE)
[![Веса DustSegANE: CC BY-NC-SA 4.0](https://img.shields.io/badge/DustSegANE%20Weights-CC%20BY--NC--SA%204.0-orange)](MODEL_LICENSE.md)

</div>

**DustGone** — нативная утилита для **macOS (Apple Silicon)**, созданная специально для точного автоматического и полуавтоматического удаления пыли, ворсинок, длинных изогнутых волосков и пятен с предметных и макрофотографий в сквозной точности **16 бит**.

Приложение сфокусировано именно на предметной ретуши (не перегружено функциями универсального фоторедактора), работает **полностью локально** на нативных фреймворках Apple (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`, `AppKit`, `SwiftUI`) без сторонних Swift-пакетов и облачных вызовов, гарантируя **побитовую неизменность пикселей вне масок (`outsideMaskDiffCount == 0`)**.

> [!NOTE]
> **Экспериментальный открытый проект:** DustGone уже подходит для практической 16-битной ретуши предметных фото, однако точное автоматическое распознавание мелкой пыли, ворсинок, изогнутых волосков и расфокусных пятен на реальном пластике, металле, стекле и FDM-печати остаётся сложной исследовательской задачей. Относитесь к `v1.3.0` как к рабочей экспериментальной базе — сложные реальные кейсы, критика и PR по улучшению детекции, реставрации и скорости в рамках этой концепции очень приветствуются!

---

## Видеодемонстрация

| Очистка 16-битных предметных фото (0:36) | Рабочий процесс за 4 клика в реальном времени (0:36) |
| :---: | :---: |
| [![Смотреть демонстрацию 16-битной очистки](docs/assets/video_showcase_ru.jpg)](https://github.com/kirill7006/DustGone/releases/download/v1.3.0/DustGone_Showcase_RU_1080p.mp4) | [![Смотреть рабочий процесс студии](docs/assets/video_workflow_ru.jpg)](https://github.com/kirill7006/DustGone/releases/download/v1.3.0/DustGone_Workflow_RU_1080p.mp4) |

*Полные ролики 1080p 60 fps со студийным звуком приложены в разделе [GitHub Releases (`v1.3.0`)](https://github.com/kirill7006/DustGone/releases/latest).*

---

## Примеры «До / После» в авторежиме

Все примеры ниже обработаны автоматически через Release `dustgone 1.3.0` строго **в базовом Авторежиме по умолчанию (`--profile autoMaterial --backend hybrid`)** — без ручных кистей, масок и подкрутки ползунков — на реальных **16-битных предметных TIFF-снимках (`Adobe RGB`)** и открытых макрофотографиях (**Public Domain / CC0 / CC BY 4.0**):

<p><strong>1. Предметная съёмка 16 бит — чёрная подставка FDM в ¾ (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — удалены белые ворсинки и яркая пыль на диагональных слоях печати и фасках без размытия рельефа (<code>120</code> дефектов / <code>3 862 px</code>):</p>
<p><img src="docs/examples/v130_product_01_fdm_ridges.png" alt="Предметная съёмка 16 бит: очистка слоёв FDM в Авторежиме" width="100%"></p>

<details>
<summary>Показать точную пиксельную маску изменений (0 отличий вне масок)</summary>

<p><img src="docs/examples/v130_product_01_fdm_mask.png" alt="Точная пиксельная маска изменений на чёрной FDM-подставке" width="100%"></p>

</details>

<p><strong>2. Предметная съёмка 16 бит — волосок на белом корпусе и стык с FDM (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — убран тёмный изогнутый волосок на матовом пластике и пыль на чёрной кромке подставки при полной чёткости стыка (<code>33</code> дефекта / <code>2 058 px</code>):</p>
<p><img src="docs/examples/v130_product_02_white_housing_hair.png" alt="Предметная съёмка 16 бит: удаление волоска с белого корпуса" width="100%"></p>

<p><strong>3. Предметная съёмка 16 бит — стекло ЖК-экрана, цифры и рамка (<code>3307×4961</code>, <code>16-bit Adobe RGB</code>)</strong> — убраны пятна и пыль со стекла, белой рамки и чёрного бортика рядом с ЖК-цифрами, сами сегменты полностью защищены (<code>50</code> дефектов / <code>3 277 px</code>):</p>
<p><img src="docs/examples/v130_product_03_lcd_bezel.png" alt="Предметная съёмка 16 бит: защита ЖК-цифр и очистка стекла" width="100%"></p>

<p><strong>4. Макросъёмка волокна на ватной палочке (<code>4936×3296</code>, <code>CC BY 4.0</code>)</strong> — тёмная ворсинка удалена без размытия тонких волокон (<code>320</code> дефектов):</p>
<p><img src="docs/examples/v130_real_01_fiber_macro.png" alt="Удаление тёмного волокна в Авторежиме" width="100%"></p>

<p><strong>5. Виниловая пластинка 24 Мп (<code>6000×4000</code>, <code>Public Domain</code>)</strong> — светлая пыль удалена с сохранением рельефа микродорожек (<code>141</code> дефект):</p>
<p><img src="docs/examples/v130_real_02_vinyl_24mp.png" alt="Очистка винила 24 Мп от пыли в Авторежиме" width="100%"></p>

<p><strong>6. Микросхема с лазерной маркировкой (<code>1920×1440</code>, <code>CC0 1.0</code>)</strong> — пыль убрана вокруг символов без малейшего повреждения гравировки:</p>
<p><img src="docs/examples/v130_real_03_ic_lettering.png" alt="Защита лазерной маркировки в Авторежиме" width="100%"></p>

---

## Нативный интерфейс macOS

| Светлая тема (маски дефектов) | Тёмная тема (маски дефектов) |
| :---: | :---: |
| ![Светлая RU](docs/screenshots/dustgone_light_ru.png) | ![Тёмная RU](docs/screenshots/dustgone_dark_ru.png) |

| Разделитель «До / После» | Сравнение при масштабе 200% |
| :---: | :---: |
| ![Разделитель](docs/screenshots/dustgone_split_light.png) | ![Зум 200%](docs/screenshots/dustgone_zoom200_light.png) |

---

## Как это работает и ключевые возможности

<div align="center">
  <img src="docs/assets/pipeline_ru.png" alt="Сквозной 16-битный конвейер DustGone" width="100%">
</div>

- **Сквозная глубина 16 бит и точность цвета:** Декодирование и экспорт **16-битного TIFF** (`Uncompressed`, `LZW`, `PackBits`), 16-битного PNG и 8-битных форматов без промежуточного урезания до 8 бит, с побайтовым сохранением встроенных ICC-профилей (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto / ROMM RGB`), метаданных EXIF/IPTC/XMP и ориентации EXIF (`1...8`). Исходные файлы никогда не перезаписываются.
- **Гибридное распознавание ANE + классическая физика (`93.1%` ANE):** Совмещает нейросетевую сегментацию **ConvNeXt-Small U-Net (`DustSegANE`)** (`637 / 684` операций на Apple Neural Engine, `0` на CPU) и каскад-классификатор с многомасштабной 16-битной морфологией, детектором волосков Гессе, тензором структуры поверхности и защитными щитами для **границ изделия, надписей/гравировки, монохромных ЖК-цифр, бликов и слоёв FDM-печати**.
- **Реставрация в линейном свете (`Float32`):** Выбирает оптимальный метод под каждый тип дефекта (`FrequencySelectiveInpainter` на 2D FFT, решатель Дирихле `PoissonBlender`, направленный алгоритм для FDM и шлифованного металла, `PatchTexture`, `RibbonHairInpainter` с учётом теневого ореола и `SmudgeInpainter` для полупрозрачных пятен). Пиксели за пределами растушёванной маски не меняются ни на один бит.
- **Предочистка галереи и сессионный кэш `SparseDelta16` (`v1.3.0`):** Кнопка **«Очистить необработанные (N)»** над левой панелью последовательно подготавливает только ещё не обработанные кадры со статусами и отменой. Изменённые 16-битные пиксели сохраняются в компактные LZFSE-дельты с лимитом **1.5 ГБ LRU** (полностью удаляются при закрытии приложения), благодаря чему переключение фото и пакетный экспорт обходятся без повторного расчёта.
- **Три режима, зоны и ручные инструменты:** Плавное переключение между `Авто`, `Полуавто` (спорные дефекты с подтверждением) и `Ручной`; переход по дефектам (`Tab` / `Shift+Tab`, `X`), маски зон (`Автокисть` `A`, `Защита` `P`, `Выделить объект`, опциональный `SAM 2.1 Tiny` `S`), диагностика `Spot Check` (`H`), калибровка по образцу `Sample Dust` (`K`), точечное удаление (`J`), пятно (`O`), трассировка волоска (`L`), кисть/ластик маски (`B` / `E`) и быстрый ROI-Undo/Redo.
- **Рекомендуемая связка с Capture One:** Проявите RAW-файлы (баланс белого, свет, цветокоррекция, профиль оптики) в **Capture One**, выгрузите **16-битный TIFF** (`LZW` или `Uncompressed` с сохранением ICC), выполните обеспыливание в **DustGone** и получите чистый 16-битный TIFF без изменения каталогов Capture One и без потери камерного цвета.

---

## Быстрый старт

### Системные требования
- **Mac на Apple Silicon (`arm64`)** — M1, M2, M3, M4 и новее (рекомендуется от `16 ГБ` объединённой памяти для пакетной работы)
- **macOS 15.0+**
- **Только для сборки из исходников:** Xcode 16+ / Swift 6.0+

### 1. Установка готовой сборки (Gatekeeper)

Релизный архив (`DustGone-v1.3.0-macos-arm64.zip`) уже включает нативное приложение, CLI-утилиту `dustgone`, `DustClassifierANE` и `DustSegANE v0.6.0` (`CC BY-NC-SA 4.0`). Так как сборка подписана локальной **ad-hoc подписью** без платной нотаризации Apple Developer ID:

1. Скачайте и распакуйте `DustGone-v1.3.0-macos-arm64.zip` из [GitHub Releases](https://github.com/kirill7006/DustGone/releases/latest) и перенесите `DustGone.app` в `/Applications/`.
2. Один раз снимите карантин macOS перед первым запуском:
   ```bash
   xattr -cr /Applications/DustGone.app
   ```
3. Запустите **`DustGone.app`** (или CLI через `/Applications/DustGone.app/Contents/Helpers/dustgone --help`).

### 2. Сборка из исходников

```bash
# 1. Прогон базовых 16-битных тестов (работает сразу без скачивания весов 108 МБ)
swift test --parallel --num-workers 2

# 2. (Опционально, для гибридного ANE-режима) Скачать и проверить DustSegANE v0.6.0 (CC BY-NC-SA 4.0)
./scripts/download_models.sh

# 3. Собрать Release DustGone.app + CLI, скомпилировать модели Core ML и подписать ad-hoc
./scripts/build_app.sh

# 4. Запустить приложение
open build/Release/DustGone.app

# 5. Проверить статус ANE (MLComputePlan) и моделей
./build/Release/DustGone.app/Contents/Helpers/dustgone doctor
```

> **Опциональные модели** (устанавливаются в `~/Library/Application Support/DustGone/Models/`, `Apache-2.0`):
> - **SAM 2.1 Tiny** (`apple/coreml-sam2.1-tiny`) для выделения объекта по клику (`S`): `./scripts/install_v3_models.sh`
> - **Big-LaMa FP32** (`saic-mdal/lama`) для экспериментов с `--allow-ml`: `./scripts/install_optional_lama_coreml.sh`

---

## Профили материалов, горячие клавиши и CLI / MCP

### 11 профилей материалов (`--profile`)
| Профиль | Поверхность | Особенности |
| :--- | :--- | :--- |
| `autoMaterial` | **Авто (рекомендуется)** | Незаметная фоновая изоляция объекта, зон материалов и ЖК-цифр без загромождения экрана масками |
| `mattePlastic` | Матовый пластик | Сбалансированный поиск светлой/тёмной пыли и ворсинок (`adaptive`) |
| `glossyPlastic` | Глянцевый пластик, акрил | Усиленная защита бликов (`0.86`), мягкое растушёвывание краёв |
| `metal` | Анодированный и гладкий металл | Защита кромок фасок и зеркальных отблесков |
| `brushedMetal` | Шлифованный / сатинированный металл | Защита направленной риски и текстурная реставрация по направлению штриха |
| `fdmPrint` | 3D-печать FDM / FFF | Сильная защита периодических слоёв + поиск волосков поперёк слоёв |
| `fdmDark` | Тёмный филамент FDM | Настроен на светлую пыль и волокна на тёмных слоях FDM |
| `fdmLight` | Светлый филамент FDM | Поиск светлых и тёмных дефектов на светлой FDM-поверхности |
| `glassDisplay` | Стекло, ЖК / OLED экраны | Максимальная защита бликов и цифр/маркировки (`textProtection 0.95`) |
| `complexTexture` | Ткань, кожа, карбон, керамика | Консервативные пороги с частотно-разделённым синтезом фактуры |
| `custom` | Пользовательский профиль | Обновляется в реальном времени (`< 50 мс` через кэш вероятностей) |

### Горячие клавиши студии *(работают в русской и английской раскладках)*
- **Инструменты:** Просмотр (`V`), Точечное удаление (`J`), Трассировка волоска (`L`), Удаление пятна (`O`), Кисть маски (`B`), Ластик маски (`E`), Пипетка образца пыли (`K`), Автокисть (`A`), Кисть защиты (`P`), SAM 2 выделение (`S`), Размер кисти (`[` / `]`)
- **Просмотр и разбор:** Маски (`M`), Зоны (`Z`), Spot Check (`H`), Удерживать `\` (Оригинал «До»), Переход по дефектам (`Tab` / `Shift+Tab`, Вкл/Выкл `X`), Спорные дефекты (`N` / `⇧N` / `Return` / `Delete`)
- **Файлы и пакет:** Открыть (`⌘O`), Папка (`⇧⌘O`), Экспорт (`⌘E`), Очередь экспорта (`⇧⌘E`), Копировать/Применить настройки и зоны (`⇧⌘C` / `⇧⌘V`), Undo/Redo (`⌘Z` / `⇧⌘Z`), Масштаб Вписать/100%/200% (`⌘0` / `⌘1` / `⌘2`)

### CLI (`dustgone`) и MCP-сервер
```bash
dustgone analyze input.tiff --profile autoMaterial --backend hybrid --json
dustgone mask input.tiff --out mask.png --profile brushedMetal
dustgone clean input.tiff --out cleaned.tiff --profile autoMaterial --format tiff-lzw
dustgone batch ./to_clean --out-dir ./cleaned --profile autoMaterial --format tiff-lzw --json
dustgone profiles --json
dustgone bench-restore --out restore_report.json --strips-dir ./qa_strips   # 15-сценарный тест
dustgone doctor
dustgone mcp   # локальный stdio JSON-RPC 2.0 MCP-сервер (см. docs/MCP_CONFIG.md)
```

---

## Экспериментальный проект и идеи для улучшений

DustGone публикуется как **открытый экспериментальный проект**. Ключевая цель — развивать инструмент строго в рамках исходной концепции: быстрая, полностью локальная утилита без внешних зависимостей для **16-битной ретуши на нативном macOS (Apple Silicon)** с **побитовой неизменностью пикселей вне маски (`outsideMaskDiffCount == 0`)**, не превращая её в тяжёлый универсальный фоторедактор или облачный/Python-стек.

Если вы снимаете предметку/макро или работаете с обработкой изображений, Metal или Core ML — особенно приветствуются улучшения по таким направлениям:

- **Точность детекции на сложных поверхностях:** более уверенный захват тонких изогнутых волосков поверх ярких бликов и фасок, полупрозрачной пыли на стекле/акриле и ещё меньшее число ложных срабатываний на гравировке и регулярных микротекстурах.
- **Полностью открытая замена весов `Apache-2.0 / CC0`:** сбор открытых макрофотографий с пылью/ворсом для обучения модели без ограничений `CC BY-NC-SA 4.0` вместо `DustSegANE`.
- **Текстурная 16-битная реставрация:** более чистое восстановление в линейном свете при пересечении волосков с чёткими гранями, направленным сатином шлифованного металла и слоями FDM-печати.
- **Оптимизация под Metal и ANE (Apple Silicon):** перенос части многомасштабных ядер на Metal и снижение пикового потребления RAM при пакетной обработке 45–60 Мп.
- **Эргономика студии:** доработка клавиатурного разбора спорных дефектов, ещё более удобный обмен 16-битными TIFF с Capture One и VoiceOver / Accessibility.

<details>
<summary>Живой сложный кейс (простор для улучшений): слегка расфокусные пятна на матовом пластике</summary>

<p>В авторежиме более резкие пылинки у кромки убраны, а два мягких малоконтрастных расфокусных пятна на матовой задней крышке намеренно оставлены нетронутыми вместо риска смазать фактуру пластика — хороший наглядный ориентир для дальнейшего улучшения детектора расфокуса:</p>
<p><img src="docs/examples/v130_product_04_back_casing_edgecase.png" alt="Сложный кейс: слегка расфокусные пятна на матовом пластике" width="100%"></p>

</details>

Текущие измеренные ограничения описаны в [PROJECT_STATE.md](PROJECT_STATE.md), инженерные требования — в [CONTRIBUTING.md](CONTRIBUTING.md), а идеи и баги можно присылать через [Issues / Proposals](https://github.com/kirill7006/DustGone/issues/new/choose).

---

## Раздельное лицензирование и коммерческое использование

Проект использует схему **раздельного лицензирования (Split Licensing)**: весь код открыт под **Apache-2.0**, при этом честно соблюдаются ограничения исходных датасетов для весов `DustSegANE`:

| Компонент | Лицензия | Коммерческое использование | Примечание |
| :--- | :--- | :---: | :--- |
| **Исходный код, CLI, MCP, GUI, документация** (`Sources/`, `Tests/`, `scripts/`) | **Apache-2.0** ([`LICENSE`](LICENSE)) | **Да** | Включает патентную лицензию; приветствуются PR ([`CONTRIBUTING.md`](CONTRIBUTING.md)) |
| **`DustClassifierANE` и `testdata/real_samples/`** | **Apache-2.0 / CC0 / Public Domain** ([`SOURCES_AND_LICENSES.md`](testdata/SOURCES_AND_LICENSES.md)) | **Да** | Обучена строго на синтетике 16 бит и CC0-фотографиях |
| **Предобученные веса `DustSegANE v0.6.0`** (`DustSegANE.mlmodelc`) | **CC BY-NC-SA 4.0** ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)) | **Нет** *(Non-Commercial)* | Обучена на выборках с участием MVTec AD и VisA |
| **Опциональные `SAM 2.1 Tiny` и `Big-LaMa`** | **Apache-2.0** ([`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)) | **Да** *(по условиям апстрима)* | Скачиваются отдельно скриптами пользователя |

> **Полностью коммерчески чистый режим (`Apache-2.0`):** при сборке из исходников пропустите `./scripts/download_models.sh` либо удалите `DustSegANE.mlmodelc` из `DustGone.app/Contents/Resources/` и `DustGone_DustGoneCore.bundle/Contents/Resources/` — приложение автоматически переключится на 100% Apache-2.0 режим **`classicalPhysics` + `DustClassifierANE`**.

---

## Подробная документация и отчёты

- Архитектура и 16-битный конвейер: [ARCHITECTURE.md](ARCHITECTURE.md)
- Воспроизводимые замеры `v1.3.0`, память, телеметрия ANE и A/B/C тест LaMa: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- Текущее состояние проекта, подпись и ограничения: [PROJECT_STATE.md](PROJECT_STATE.md)
- История версий: [CHANGELOG.md](CHANGELOG.md)
- Гайд по контрибьютингу: [CONTRIBUTING.md](CONTRIBUTING.md) · Скрипты: [scripts/README.md](scripts/README.md) · Сторонние лицензии: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
