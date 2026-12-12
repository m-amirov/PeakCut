# PeakCut Editorial Intelligence V1 — аудит и production preparation

Дата: 2026-12-12
Baseline: `db753e970411a9ec0429992c94338f7c3826c642`
Источник: `data/users/u_local/cinematic/cin-fe3a4e9cfefd42/source.mkv`
Source SHA-256: `807f526b5f876a00ee1284d491766d3591dcf85987f7dd50e368826544771937`

## Статус

Editorial Intelligence V1 подготовлен как отдельный opt-in слой. Story Arc Intelligence V1.3, Signature V3.1, Director и предыдущий MP4 не изменялись. Подготовлены три source-bound preview-плана без рендера и один компактный сравнительный запрос без отправки провайдеру.

Техническое состояние preview-планов: `PASS` для локальной проверки канонических интервалов и длительности. AI/editorial review, ручное прослушивание и художественная приёмка: `NOT_RUN`.

## Почему текущий ролик получил 85/100

Whole Arc Review принял только `c01` и выбрал:

- hook: `dialogue-0128`, source `716.666–734.666`;
- payoff: `dialogue-0356`, source `1858.190–1863.590`;
- reason: `Strong narrative arc regarding a drug debt, with clear setup and escalation.`

Это объясняет техническую связность, но не доказывает сильный hook. В фактическом MP4 первые `16.364 s` заняты одной длинной экспозиционной репликой `dialogue-0128`; `viral-scene-report.json` имеет `status=UNKNOWN`, а batch ranking не дал конкурентных оценок. Остальные варианты Whole Arc были отвергнуты как тематически несвязные или фрагментированные, поэтому система сравнивала один приемлемый story-arc с отклонёнными альтернативами, а не три сильных редакторских концепции.

Контакт-лист также показывает пять первых последовательных кадров одной экспозиционной сцены, после чего монтаж переходит к отдельным поздним контекстам. Это согласуется с timeline и объясняет слабую художественную выразительность при техническом PASS.

## Natural duration против фактической длительности

В сохранённом плане:

- Whole Arc `natural_duration_seconds = 38.012 s`;
- сумма пяти сохранённых канонических unit-интервалов = `37.492 s`;
- внутри выбранного story есть `0.520 s` паузы между `dialogue-0355` и `dialogue-0356`; она входит в natural span, но не вошла в сумму retained intervals;
- все пять сегментов имеют `playback_speed = 1.1`;
- `37.492 / 1.1 = 34.0836 s`, план округлён до `34.084 s`;
- `ffprobe` для MP4 показывает `34.100 s`, 1023 кадров при 30 FPS.

Следовательно, подтверждены два штатных механизма: удаление source gap `0.520 s` и изменение скорости `1.1x`. В текущих артефактах нет признака потери целой канонической реплики или неполной phrase: `dropped_incomplete_phrases=0`, final ASR coverage `114/114`, source-audio preservation проверен для `5/5` сегментов. Это не заменяет ручное прослушивание: intelligibility и художественная приемка остаются `NOT_RUN`.

## Editorial Intelligence V1

Новый модуль [studio/editorial_intelligence.py](../studio/editorial_intelligence.py) использует начальные эвристические веса:

| Dimension | Weight |
|---|---:|
| Hook strength | 25% |
| Payoff strength | 25% |
| Entertainment value | 20% |
| Narrative clarity | 15% |
| Pacing | 10% |
| Economy of dialogue | 5% |

Оценка не является retention forecast и не является render gate. Неполная оценка остаётся `unknown`, а verdict `technically_coherent_but_boring` допустим. Source-time distance, число моментов и длительность сами по себе не увеличивают score. Preview builder принимает только полные канонические units и работает на native speed `1.0`; gap между source-интервалами не восстанавливается и не превращается в padding.

## Три монтажные концепции

Оценки ниже — `LOCAL_HYPOTHESIS`, подготовленная для относительного сравнения до AI/human review; это не подтверждённая художественная оценка.

### 1. «Семья, которой нет» — Meme & Comedy

Предполагаемая длительность: **32.180 s**. Local hypothesis: **94.20/100**.

Hook: `dialogue-0815` — «Вы все умрёте», затем мгновенный переворот «но вместе, как семья».
Развитие: `dialogue-0817` признаёт, что это не настоящая семья и Дэвид — мелкий наркоторговец.
Payoff: `dialogue-0818` перечисляет абсурдные роли дочери, сына и жены.
Финал: `dialogue-0819` — сухая реакция «Спасибо, Дэвид. Класс. Мы никому не расскажем».

Source intervals:

- `dialogue-0815` / `event-0318`: `4281.658–4283.058`
- `dialogue-0816` / `event-0318`: `4283.498–4285.498`
- `dialogue-0817` / `event-0318`: `4287.066–4297.426`
- `dialogue-0818` / `event-0319`: `4297.626–4313.286`
- `dialogue-0819` / `event-0321`: `4313.646–4316.406`

Почему досмотрят: опасность понятна с нулевой секунды, а зритель ждёт, насколько далеко герой разрушит собственную легенду.
Риск: отдельные русские ASR-слова требуют listening/visual QA перед рендером.

### 2. «Гигантский паук и семейный бизнес» — Meme & Comedy

Предполагаемая длительность: **57.212 s**. Local hypothesis: **91.95/100**.

Hook: `dialogue-0838` — «Он укусил меня за яйца!»
Развитие: `dialogue-0863` раскрывает, что причина — гигантский паук.
Payoff: `dialogue-0882` — требование принести сына вместе с его «гигантскими яйцами».
Развязка: `dialogue-0883`–`0884` превращают решение в абсурдный спор: «мы его не бросим — просто оставим здесь».

Source intervals:

- `dialogue-0838` / `event-0344`: `4546.314–4560.646`
- `dialogue-0863` / `event-0361`: `4701.774–4708.054`
- `dialogue-0882` / `event-0370`: `4775.550–4788.830`
- `dialogue-0883` / `event-0371`: `4790.266–4802.266`
- `dialogue-0884` / `event-0373`: `4803.226–4814.546`

Почему досмотрят: hook и callback сильнее всего из трёх вариантов; причина и последствия остаются в одной комической линии.
Риск: source envelope `268.232 s`, gaps `211.020 s`; расстояние не используется как преимущество и должно быть проверено на рваность в реальном preview.

### 3. «Улыбайтесь: вторичная проверка» — Conflict & Unexpectedness

Предполагаемая длительность: **33.040 s**. Local hypothesis: **86.75/100**.

Hook: `dialogue-0448` — «На вторую линию! Мы влипли».
Развитие: `dialogue-0451` заставляет всех улыбаться и изображать семью; `dialogue-0455` задаёт прямой вопрос о контрабанде.
Payoff: `dialogue-0459`–`0460` — приказ запустить двигатель и вывести всех из фургона.
Финал: `dialogue-0461` — попытка вынести ребёнка и выйти из машины.

Source intervals:

- `dialogue-0448` / `event-0198`: `2334.810–2341.090`
- `dialogue-0451` / `event-0199`: `2348.062–2353.462`
- `dialogue-0455` / `event-0202`: `2376.122–2378.802`
- `dialogue-0459` / `event-0204`: `2390.650–2394.850`
- `dialogue-0460` / `event-0205`: `2395.210–2401.730`
- `dialogue-0461` / `event-0205`: `2402.010–2409.970`

Почему досмотрят: самый ясный конфликтный вариант — план, проверка и немедленное осложнение без длинной завязки.
Риск: финал — ситуационная развязка, не punchline; фактическая сила зависит от лиц, реакций и звука.

## Exact preflight

Артефакт: `data/users/u_local/cinematic/cin-fe3a4e9cfefd42/editorial-intelligence-preflight.json`.

- status: `READY_NOT_SENT`
- full-source canonical units: `1205`; semantic blocks: `464`
- source cache: `REUSED_FULL_SOURCE`; ASR rerun: `false`
- model: `google/gemini-3.1-flash-lite`
- one request, `768` output tokens, `json_object`, no images/audio
- prompt: `10458` UTF-8 bytes, SHA-256 `d7285638a5c1065c3bd80955adbf76bf4e9c802ff9c4736385a720816f0c168f`
- serialized request: `11323` bytes, SHA-256 `b79178ba80aaba3914fade01551a99baa1aaf17bebd1f80d7f80636a8d669f28`
- schema SHA-256: `2239b76b8d1ae733bffa2ffbbf9f247b6134fd9cb09d3fc49222b667b9bb3f26`
- request key: `2b16d98135ddc0ee63fd372499f40c15ad87ce198783ebf66b397fba76dda79a`
- estimated maximum: `$0.00202350`; ledger remaining before request: `$0.05150406`
- permission: `NOT_GRANTED`; provider request sent: `false`; new paid calls: `0`

Никакого платного запуска, повторного ASR или рендера не выполнялось. Старый `result.mp4` и пользовательские данные сохранены.

## Engineering changes and gates

- Добавлены `studio/editorial_intelligence.py`, `tools/prepare_editorial_intelligence.py` и `tests/test_editorial_intelligence.py`.
- Новый тест зарегистрирован в `tests/run.py`.
- Целевой тест проверяет веса, unknown/boring verdict, exact source binding, полные units, source-gap accounting и fail-closed validation.
- Human listening, artistic acceptance, real preview MP4, visual continuity and retention: `NOT_RUN`.
