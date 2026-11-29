# Stage 6C: Cinematic Director, Dialogue Priority и Smart Reframing

## Контракт

Stage 6C сохраняет существующий Cinematic Edit и добавляет bounded-планирование:

1. Discovery находит релевантные события и речь по всему исходнику. Для Character
   Edit локальный global discovery индексирует всю временную шкалу, а не только
   восемь локально сильных событий, и строит диверсифицированный пул кандидатов.
2. Director формирует концепцию, hook/build-up/climax/outro, целевого персонажа,
   порядок событий и утверждённые shot IDs.
3. Планировщик принимает только утверждённые или ограниченно расширенные кандидаты
   Director и записывает причину выбора в `edit-plan.json`.

Модели по умолчанию: `google/gemini-2.5-flash-lite` для Discovery и
`google/gemini-2.5-flash` для Director. В запросы передаются bounded summaries и
представительные кадры, а результаты кэшируются в `ai-scene-selection.json` и
`director-report.json`. Для Character Edit наличие любого лица не считается
подтверждением персонажа: нужен ответ Director и временное evidence трека subject.
Подтверждённые reference frames могут быть выбраны пользователем непосредственно
из исходного видео. Используются несколько ракурсов и условий освещения; SFace/
устойчивый локальный descriptor служат только retrieval evidence и не заменяют
cross-event identity gate. Новое событие допускается только после независимого
multi-view match и сохраняется с причиной отказа/подтверждения.

## Каноническая речь

`audio_language` и `audio_track_index` выбирают конкретную дорожку MKV. Локальный
ASR строит законченные фразы с естественными границами, после чего
`retained_dialogue_timeline` используется одновременно микшером, captions и
quality gate. Гипотетические слова, пересекающие source boundary, не переносятся
в монтаж. При отсутствии подходящей речи сохраняется причина ограниченного
повторного поиска; режим Music Only не используется как скрытая подмена.

Для режима Dialogue + Background Music музыка обрабатывается отдельным stem:
речь нормализуется отдельно, music ducking использует retained-dialogue/VAD окна,
12–18 dB drop, attack 20–50 ms, release 300–600 ms и true-peak limiter -1 dBTP.
`audio-metrics.json` явно разделяет stem diagnostics и не выдаёт RMS за доказательство
разборчивости. В режиме Original Audio отдельный music stem имеет статус
`NOT_APPLICABLE`.

Для Character Edit финальный микс дополнительно проверяется по active speech/music
balance 12–18 dB, integrated loudness −16…−14 LUFS, short-term loudness и true
peak не выше −1 dBTP. Эти измерения не заменяют человеческое прослушивание.

## Smart Reframing

Для лица используется локальный YuNet из OpenCV Zoo (`studio/models`), с локальной
лицензией MIT и Haar/saliency fallback для совместимости. YuNet даёт shot-level
detections; temporal association по IoU и appearance descriptor строит subject
tracks. Траектория сглаживается, проверяется headroom/safe zone и сохраняется в
`crop-diagnostics.json`. При отсутствии доказанного безопасного crop используется
blurred-background letterbox, а не растяжение исходника или доминирующие чёрные поля.
Adaptive foreground использует упорядоченные FFmpeg bounds для случаев, когда
foreground меньше, равен или больше canvas. После рендера он дополнительно
проверяется по декодированным пикселям: geometry-visible area, отсутствие
blur-only кадров и положение target сохраняются в `foreground-pixel-verification.json`.
Adaptive foreground не получает автоматический зачёт полной vertical composition;
зачёт возможен только при фактическом покрытии canvas и подтверждённых пикселях.

## Gates и артефакты

Технический gate проверяет requested/planned/actual duration, независимые video/audio
stream durations, source boundaries, duplicate shots, full decode, crop trajectory,
audio component diagnostics, retained dialogue и наличие burned-in caption pixels.
Global discovery сохраняет `global-discovery.json` с охватом исходника, каждой
принятой/отклонённой строкой и причиной отказа; для Character Edit также доступны
`selection-audit.json`, `director-shot-report.json`, `character-coverage.json`,
`speech-music-balance.json` и `captions-timeline-report.json`.
Отдельно сохраняются `director-report.json`, `edit-plan.json`, `crop-diagnostics.json`,
`audio-metrics.json`, `captions-timeline.json`, `contact-sheet.jpg`, MP4 и диагностические
WAV stems, а для сравнительного replay доступны `pixel-verification-report.json` и
`comparative-contact-sheet.jpg`. Artistic, listening, owner и rights acceptance не выводятся из технического
PASS: их значения остаются `NOT_RUN` или `BLOCKED`, пока нет соответствующего
фактического доказательства.

Для приёмочного прогона с «Главным героем» без подтверждённой лицензии добавляемой
музыки создаётся безопасный 30-секундный Original Audio результат, а музыкальная
приёмка явно блокируется. Наличие неизвестного трека не является доказательством прав.
