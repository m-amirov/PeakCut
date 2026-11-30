# Stage 6D.3 solver audit: r42

Статус аудита: `ENGINEERING_COMPLETE; PRODUCTION_SEMANTIC_BLOCKED`.
Новые платные AI-вызовы: `0`, все production-прогоны использовали сохранённые r42 analysis/Director/ASR/VAD кэши.

## Точная первопричина

Блокировка 290/900 имела три независимых дефекта в пути solver/plan:

1. `block_capacity_variants()` отбрасывал ёмкие варианты после сортировки и фиксированного `variants[:96]`; кроме того, длительность считалась по сумме перекрывающихся интервалов.
2. Покрытие dialogue block требовало все законченные utterances большого события и не позволяло выбрать отдельную завершённую реплику атомарно.
3. `solve_semantic_timeline()` сводил состояния по frames и bounded beam терял разные source footprints. В production boundary rebuild дополнительно отбрасывал весь parent shot, если caption timeline, построенный из ограниченного контекста, не видел конец уже выбранной semantic unit.

Исправленная проверка сохраняет фактические source interval overlap, использует VAD-safe subintervals для visual-only вариантов, восстанавливает completion proof только при наличии всех слов и полном source coverage semantic unit, а DP хранит cross-block footprint только там, где реальное пересечение возможно. При доказанной верхней границе ниже target статус теперь `INSUFFICIENT_VERIFIED_MATERIAL`; ограниченный поиск не маскируется под `INFEASIBLE`.

## Воспроизведение и сверка

Обезличенный fixture: `tests/fixtures/stage6d_r42_solver.json.gz.b64`.
Регрессия: `tests/test_cinematic_stage6d_r42.py`.

Сохранённый r42 failed input воспроизводит `total_frames=290` без FFmpeg, ASR и AI. Исправленный fixture solver на source-backed candidate pool достигает ровно `900` кадров (`FEASIBLE`). Независимый exhaustive reference solver достигает `900` на сохранённом 18-вариантном source-backed witness subset; это проверка достижимости, а не художественная приёмка.

| Единица | r42 fixture |
|---|---:|
| Уникальные global parent shots | 89 |
| Уникальные strict accepted source intervals | 71 |
| Strict candidate records | 300 |
| `reused_cached` records | 255 |
| Варианты до pruning | 1924 |
| Варианты после pruning | 1924 |
| Persisted failed variants | 9 |
| Persisted failed duration | 290 frames |
| Исправленный solver target | 900 frames |

`89 global candidates` — уникальные parent-shot candidates. `255 reused_cached records` — записи interval audit, включая derived/sub intervals и повторные audit records. Это разные единицы измерения; они не сравниваются как количество кадров или shots.

## Production reconciliation

Production evidence: `data/users/u_local/cinematic/cin-stage6d-semantic-guy-r46-audit/`.

После фактической VAD-safe проверки production pool содержит `298` вариантов. В нём 12 source-backed semantic blocks; независимая сумма максимальных неперекрывающихся вариантов по всем этим блокам, даже без ограничения Director order, равна `341 frames = 11.367 seconds`. Это строгая верхняя граница: она ниже `450 frames` для 15 секунд и ниже `900 frames` для 30 секунд. Поэтому production semantic edit не имеет подтверждённого 15- или 30-секундного решения.

Последовательная сверка production pool:

| Этап | Значение | Единицы и смысл |
|---|---:|---|
| Уникальные parent shots | 55 | родительские source shots после строгой проверки |
| Уникальные source intervals | 73 | фактические интервалы `(parent, source_in, source_out)` |
| Подтверждённая длительность без двойного учёта | 105.4 | секунд объединения source intervals |
| Варианты до pruning | 298 | solver variants после VAD/dialogue eligibility |
| Варианты после pruning | 298 | pruning сохранил все уникальные duration/footprint |
| Найдено bounded production solver | 289 | кадров; это не доказательство максимума |
| Независимая верхняя граница | 341 | кадров = 11.367 секунд, без Director-order ограничения |
| Ровно 900 кадров | нет | upper bound `341 < 900` |

В r42 fixture отдельная сверка сохраняет `89` уникальных global candidates, `300` strict candidate records, `71` strict accepted source intervals и `1924/1924` вариантов до/после pruning. `255 reused_cached` — это interval-audit cache records (в том числе derived/sub intervals и повторные записи), а не 255 дополнительных parent shots; поэтому `89` и `255` нельзя сопоставлять как одну и ту же единицу.

Последний production attempt был остановлен до FFmpeg: прежний bounded run зафиксировал `SEARCH_LIMIT_REACHED` при найденных 289 кадрах, а независимая верхняя граница выше доказывает `INSUFFICIENT_VERIFIED_MATERIAL`, не `INFEASIBLE` всего исходного фильма.

Случайные диалоги, Global Discovery target evidence как смысловая связь и фиктивные transition reasons не добавлялись. Сохранённые Director order и центральная тема не заменялись.

## Acceptance boundary

Plan-only gate для semantic 30-second edit не прошёл, поэтому новый реальный render не запускался. Существующий Stage 6C.5 MP4 и пользовательские данные сохранены. Художественная, listening и owner acceptance остаются `NOT_CONFIRMED`.

Обычный интерфейс содержит явный `planning_mode`: стабильный `Stage 6C.5` по умолчанию и отдельный opt-in `Experimental Semantic Director`. Скрытого downgrade нет; renderer, mixer, Smart Reframing и Storage Deduplication не изменялись.
