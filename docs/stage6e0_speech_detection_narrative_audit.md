# PeakCut Stage 6E.0 — Speech Detection & Narrative Candidate Audit

Статус: **BLOCKED / diagnostic only**. Новых платных AI-вызовов: **0**.

Отчёт не объявляет художественную, listening, owner, rights, CI, platform или publication-приёмку. Все thematic/director связи ниже остаются `not_confirmed`, если это не подтверждено сохранёнными source timestamps.

## Scope и несоответствие исходной цифры

Проверены 73 уникальных accepted source intervals r46: union после устранения перекрытий **105.400 с**. В сохранённых файлах r46 нет значения 11.367 с: r42 содержит **9.667 с**, r46 — **9.633 с**. Поэтому утверждение 105.4 → 11.367 не подтверждается именно сохранёнными r42/r46; фактическая текущая пара — 105.4 → 9.667/9.633 с.

Использованы: `capacity-audit.json`, `strict-vertical-preflight.json`, `caption-asr-cache.json`, `semantic-blocks-report.json`, `semantic-block-capacity.json`, `semantic-timeline-report.json`, `plan-only-gate.json`, Stage 6C.5 `crop-diagnostics.json`/`render-contract.json`, source reference и локальный source.mkv.

## Лестница потерь без двойного счёта

| Этап | r42 | r46 | Интерпретация |
|---|---:|---:|---|
| `global_confirmed_source_shots` | 93 / 253.0 с | 229 / 562.0 с | source-backed stage value |
| `strict_vertical_crop_intervals` | 71 / 106.1 с | 73 / 108.1 с | source-backed stage value |
| `dialogue_boundary_proven_intervals` | 71 / 106.1 с | 73 / 108.1 с | source-backed stage value |
| `vad_verified_speech_free_visual_intervals` | 36 / 35.1 с | 38 / 37.1 с | source-backed stage value |
| `thematic_semantic_blocks` | 45 / 721.5 с | 46 / 781.0 с | source-backed stage value |
| `real_montage_capacity` | 8 / 9.667 с | 11 / 9.633 с | source-backed stage value |

Raw sum accepted r46 = **108.100 с**, но union = **105.400 с**. Raw RMS-safe complement = **37.100 с**; raw difference at that stage = **71.000 с**. Это не доказательство отсутствия речи: energy complement не является speech VAD.
Из RMS-safe visual pool solver достиг только **9.633 с / 289 frames**; plan-only gate: **BLOCKED**, render не запускался. `thematic_semantic_blocks` суммирует block capacities с повторным/перекрывающимся source coverage и не является независимой длительностью.

Сохранённые r46 loss records:

- `global_confirmed_source_shots` → `strict_vertical_crop_intervals`: 453.9 с; strict preflight accepted 9:16 target trajectory.
- `strict_vertical_crop_intervals` → `dialogue_boundary_proven_intervals`: 0.0 с; no measured loss at this boundary.
- `dialogue_boundary_proven_intervals` → `vad_verified_speech_free_visual_intervals`: 71.0 с; independent source-audio VAD complement; ASR absence alone is not accepted.
- `vad_verified_speech_free_visual_intervals` → `thematic_semantic_blocks`: 0.0 с; no measured loss at this boundary.
- `thematic_semantic_blocks` → `real_montage_capacity`: 771.367 с; final planner capacity after identity, crop, speech and block constraints.

## Что доказано по 73 интервалам

- 57 интервалов имеют сохранённые ASR-слова (union 89.500 с).
- 16 интервалов имеют RMS activity, но не имеют сохранённых ASR-слов (union 16.350 с). Их статус — `uncertain`, не `non_speech_audio`.
- 56 интервалов пересекаются с сохранённым complete utterance; это source timestamp evidence, но не thematic approval.
- Музыка, ambient и SFX по текущим артефактам не размечены независимым классификатором и не прослушаны в рамках этого аудита: для каждого интервала это `NOT_MEASURED`, а не выдуманный PASS.

## Предыдущие технические отклонения

Это причины отклонений strict vertical pool r46; они относятся к 249 rejected rows, а не к 73 accepted intervals. Durations below are union per reason and are not added into the 105.4-second accepted union.
- `dialogue boundary excluded; checking only safe sub-intervals` — 9 rows, union 20.500 с.
- `source cinematic bars detected; preserve content-safe composition` — 2 rows, union 10.000 с.
- `subject trajectory exceeds safe crop` — 27 rows, union 82.500 с.
- `target reference coverage below safe threshold` — 88 rows, union 243.500 с.
- `target reference not detected` — 123 rows, union 257.000 с.

## VAD false positives и установленные средства

`_energy_vad_windows()` использует RMS, а `block_capacity_variants()` до Stage 6E передавал `active_intervals` в `overlaps_vad_activity`. Это подтверждённое смешение общей аудиоактивности с речью. Для 16 intervals без saved ASR оно даёт ровно опасную категорию кандидатов на ложное speech rejection, но без speech-specific detector нельзя честно разделить их на music / ambient / SFX.
Установленные пакеты/модели: sherpa-onnx exposes VAD APIs, but no Silero/Ten VAD model is installed; no heavy dependency or model was added.
Новый opt-in путь задаёт `speech_active`, `non_speech_audio`, `silence`, `uncertain`; ASR miss не означает silence, quiet speech с положительным speech-VAD остаётся speech-active, original audio сохраняется.

## Narrative-first diagnostic acceptance

Сохранённый локальный ASR index дал 136 complete utterance candidates. Для каждого сохранены source timestamps, context before/after, visual context candidates и `director_approval=NOT_PROVIDED`. Возможные последовательности не объявлены тематически связанными без независимого подтверждения.

| Unit | Source time | Text status | Context |
|---|---:|---|---|
| `dialogue-0001` | 224.800–234.960 | available | всех времен и народа. Хоть песню про него пиши, А а я я танцевал танцевал бы бы под под нее. нее. До Да упада. упада. Обожаю Ожаю свою свою жизнь. жи… |
| `dialogue-0002` | 239.560–242.120 | available | Опытайте Выше эти понедельники Понедельники понедельники и и не не говори. говори говори. |
| `dialogue-0003` | 245.640–247.200 | available | во Вофистите. Возвистите. Во вписите вписите. |
| `dialogue-0004` | 247.440–251.000 | available | Есть есть все, все что что мне мне нужно. нужно желаю нехорошего дня |
| `dialogue-0005` | 396.580–397.740 | available | Ему хоть бы. |
| `dialogue-0006` | 398.180–400.380 | available | Ты Это так где держишь? же? Как Как будто будто это это не не нагадание. нагасить. |
| `dialogue-0007` | 410.800–418.860 | available | Нехорошего Нехорошего Нехорошего Не Нехорошего Нехорошего Нехорошего Нехорошего Нехорошего Нехорошего хорошего для тема для для не дня дня, меня нас … |
| `dialogue-0008` | 723.260–741.480 | available | Сейчас Сейчас вам вам выход выход отдам дам, канал кадыхает. Он Он Он Он отдыхает. отдыхает. отдыхает. отдыхает. отдыхает отдыхает. Да Да Да он он он… |
| `dialogue-0009` | 741.700–749.240 | available | Решил Решил Решил стремнуть. стремнуть. стремнуть стремнуть. Я Я Я Я ваша ваша ваша оружия оружия оружия. оружия оружия наложу. положил. положи. поло… |
| `dialogue-0010` | 749.980–751.620 | available | Просто Прос<unk>тесь, возьмете. возьмете. |
| `dialogue-0011` | 753.260–754.100 | available | Парень! |
| `dialogue-0012` | 754.620–756.820 | available | Парень! Ты куда? |
| `dialogue-0013` | 845.680–846.680 | available | Что Что происходит? происходит? |
| `dialogue-0014` | 927.800–944.800 | available | Alright, stop what you're doing, Doing cause cause I'm I'm about about to to ruin ruin the the image image and the style that that you're you're used… |
| `dialogue-0015` | 957.720–962.340 | available | Старик, слушай. Я Я серьезно серьезно считаю, считаю, что что зайчик зайчик это это уже уже слег слегка перебор. перебор. перебор |
| `dialogue-0016` | 963.140–964.500 | available | Чего, Чего, чего чего? чего? чего? чего |
| `dialogue-0017` | 966.420–967.560 | available | Пардон Пардон. Пардон. Пардон. пардон Пардон. |
| `dialogue-0018` | 967.760–969.760 | available | Гролик. Кролик. Гролик. Кролик. Кролик. Все, Все, Вс<unk>, все Все? Все? Все, прости Прости. Прости. прости. прости. прости. |
| `dialogue-0019` | 970.140–983.560 | available | Эй! Эй, Эй, Эй, эй старого Староголетний сороколетный староголетный дороголетный 40-голетний летний девственник! девственник, девственник девственник… |
| `dialogue-0020` | 983.920–990.760 | available | Да. Да. Да. Да. Да. Да. Да. Да, Здравствуйте, Здрасте, Здравствуйте, Здравствуйте, Здравствуй, Здравствуйте, офицер. офицер. офицер! офицер. офицер! … |
| `dialogue-0021` | 990.980–1020.000 | available | Спасибо. Спасибо. Спасибо. Спасибо, Спасибо. Очень Очень Очень Очень Очень приятно. приятно. приятно. приятно. приятно. приятно. Откуда Откуда Откуда… |
| `dialogue-0022` | 1727.940–1728.540 | available | Yeah |
| `dialogue-0023` | 1736.660–1741.020 | available | be me and that be what I'm about I have a vibe on you my back |
| `dialogue-0024` | 1744.300–1745.460 | available | We got my |
| `dialogue-0025` | 1746.060–1750.820 | available | no check and like that money is a deploy I'm not so ya but you know my face |
| `dialogue-0026` | 1753.420–1758.820 | available | enough and when I cover When I get good good for for a a drop copa on de the coop coop chicken to get his heads go crazy |
| `dialogue-0027` | 1760.100–1767.060 | available | lazy When I We can wear wear we're we can get gonna on it be promised from a second to get on better better, hop hop up up on on a a claim train for … |
| `dialogue-0028` | 1916.660–1923.120 | available | Так, Так, Так, так, так, так. так. Надо Надо Надо же, же, же, кто кто кто внезапно внезапно внезапно решил решил решил на на на работу работу работу … |
| `dialogue-0029` | 1923.380–1957.480 | available | А А А это это это что что что Что такое? такое? такое? такое? А А А где где где вротник? вродник? вратник? вратник? Вратник, А А А а остальные осталь… |
| `dialogue-0030` | 1960.380–1971.280 | available | Это просто бог. А А А А А А что, что что что что, что если если если если если ты ты ты ты ты узнаешь, узнаешь, узнаешь, узнаешь, узнаешь узнаешь, Зн… |
| `dialogue-0031` | 1972.380–1974.520 | available | Это Это мое. мо<unk> мое. мое мо<unk> Ты Ты Ти Сейчас сейчас. Сейчас сейчас сейчас. Сейчас Сейчас |
| `dialogue-0032` | 1975.420–1984.700 | available | Эти эти эти эти эти эти. очки очки очки очки очки очки изменили изменили изменили изменили изменили мою мою мою мою жизнь. мою жизнь жизнь. жизнь жиз… |
| `dialogue-0033` | 1986.720–1988.800 | available | Да Да ты ты что что Ч<unk> за за за дела дела дела дела вообще вообще вообще? вообще? вообще? вообще вообще? |
| `dialogue-0034` | 1990.880–1997.480 | available | Надевай. Надевай. Надевай. надевай Надевай. Надевай. надевай Нет. Нет. Нет. нет Нет. Нет. нет В В В В этой этой этой этой жизни жизни жизни жизни не … |
| `dialogue-0035` | 1997.880–1999.240 | available | ты Ты Ты Ты Ты увидишь? увидишь увидишь? увидишь? увидишь? |
| `dialogue-0036` | 2002.860–2006.500 | available | Давай. Давай. Не Не могу. могу и все. |
| `dialogue-0037` | 2022.000–2024.600 | available | Давай-давай-давай. Не пешком бегом. |
| `dialogue-0038` | 2024.960–2025.800 | available | А ты. |
| `dialogue-0039` | 2027.840–2029.000 | available | Простите. |
| `dialogue-0040` | 2030.080–2036.360 | available | А вы не хотите найти себе кого-то получше. Ведь можно найти... Ну, хорошего парня. |
| `dialogue-0041` | 2037.360–2043.420 | available | А А может может быть, быть, мне мне эти эти мужики мужики не не нужно. нужны. Вот точно, они по большей части ужасны. Не Не то то слышать. слышно. |
| `dialogue-0042` | 2043.620–2046.580 | available | Просто. Просто. Да Да делайте делайте все, все, что что хотите хотите вообще. вообще. |
| `dialogue-0043` | 2052.660–2058.300 | available | Ты Ты, мой мой лучший лучший друг, друг, приятель. приятель. Знай Знай бояться бояться не не обязательно. обязательно. Если Если передумаешь. передум… |
| `dialogue-0044` | 2058.500–2059.580 | available | Я рядом. |
| `dialogue-0045` | 2230.280–2233.520 | available | Ми в доме нет других экран. |
| `dialogue-0046` | 2234.200–2236.880 | available | Прям руки больно стало. Ложись. |
| `dialogue-0047` | 3174.160–3185.240 | available | Привет! Надо поговорить. А что у тебя с голосом? Где твой австралийский акцент? Британский. Но уж австралийский акцент я ни с чем не спутаю. Я отключ… |
| `dialogue-0048` | 3185.600–3186.760 | available | Это я. |
| `dialogue-0049` | 3187.120–3192.000 | available | Хорошо. Слушай, мне надо сказать тебе что-то очень важное. Ты замужем? Нет. |
| `dialogue-0050` | 3324.740–3329.900 | available | Парень, послушай меня. Через два дня эту игру выключит Выключит навсегда. навсегда! |
| `dialogue-0051` | 3330.100–3341.280 | available | Когда запустят сиквел весь этот город, ты, все они игроки, они исчезнут навсегда. навсегда! Послушай Послушайте! меня Твою Свою жизнь. жизнь! жизнь я… |
| `dialogue-0052` | 3341.760–3345.180 | available | Я Я Я Я Я узнал, узнал, узнал, узнал, что что что что я я я я прав. прав. прав. Я Я Я был был был был был прав. прав. прав. прав. прав. |
| `dialogue-0053` | 3345.840–3352.480 | available | Это Это Это Это было было было было такое такое такое прекрасное прекрасное прекрасное Красное мгновение. мгновение. мгновение. мгновение. Я Я Я Я Я … |
| `dialogue-0054` | 3353.160–3358.320 | available | Ты Ты Ты Ты Ты же же же же так так так так сказала! сказала. сказала, сказала, сказала? Ты ты Ты Ты так так так так сказала, сказала, сказала, сказал… |
| `dialogue-0055` | 3359.160–3361.040 | available | А А я я что? что? Я Я что? что? |
| `dialogue-0056` | 3364.880–3366.160 | available | А А ты ты нет. нет. |
| `dialogue-0057` | 3369.320–3370.680 | available | А А ты не... ты нет. Нет. |
| `dialogue-0058` | 3371.520–3377.000 | available | Может быть, я я и не настоящий, но на секунду. секунду. Я Я почувствовал почувствовал себя. себя живым. |
| `dialogue-0059` | 3549.160–3551.360 | available | Не надо цепляться к деталям, ладно? |
| `dialogue-0060` | 3551.640–3552.400 | available | Ясно? |
| `dialogue-0061` | 3554.200–3555.520 | available | Я не привидение. |
| `dialogue-0062` | 3555.880–3568.740 | available | Это, конечно, очень. Но я понял. Просто я Я нормальный. Я хочу помочь своему своему другу. другу. И И И я я я я скажу. скажу, скажу. скажу. Ну Ну, Ну… |
| `dialogue-0063` | 3568.940–3573.800 | available | Ну Ну Ну и и и что? что? что? Да? Да, Да, Да, ну ну ну и и и что? что? что? Если Если Если тебя тебя тебя нет, нет, нет, это это это же. же. же. Это … |
| `dialogue-0064` | 3574.080–3592.760 | available | Значит, Значит, Значит, Значит, все все все на на на свете свете свете не не не важно. важно. важно. Что Что Что ты, ты это, это, мужчина, вообще, во… |
| `dialogue-0065` | 3593.560–3599.940 | available | Что Что может может быть быть более более более настоящего, настоящего, настоящего, чем чем чем утешить утешить утешить друга друга друга в в в беде.… |
| `dialogue-0066` | 3600.760–3602.320 | available | Но Но тогда, тогда, извини. извини. |
| `dialogue-0067` | 3605.220–3609.500 | available | А ты знаешь других охранников. Ты и всех знаешь, что. |
| `dialogue-0068` | 3609.780–3611.100 | available | Приятель. |
| `dialogue-0069` | 3611.460–3613.580 | available | Давай устроим нехороший. |
| `dialogue-0070` | 3639.780–3644.940 | available | Как вы сюда попали? попали легко Легко. я Я знаю знаю твоего твое твоего охранника. охранника охранника. Джимми? джими Джимми? |
| `dialogue-0071` | 3645.140–3655.340 | available | его Его зовут зовут Луижи. луижи Луижи. Если если бы б ты ты хоть хоть потрудился потрудился выучить выучить его его имя, имя имя, он он бы бы тебя т… |
| `dialogue-0072` | 3656.180–3685.520 | available | ты Ты Ты, Ты, Ты Ты, парень парень, парень парень парень, в в в в голубой голубой голубой голубой Голубой рубах? рубай? рубайке? рубах? рубай рубай? … |
| `dialogue-0073` | 3686.900–3688.780 | available | А А с с кем кем ты ты говоришь? говоришь? |
| `dialogue-0074` | 3690.900–3697.040 | available | Извини. Извини, просто Просто с с с кем кем кем ты ты ты говоришь? говоришь, говоришь, такая такая твоя твоя классическая классическая классическое р… |
| `dialogue-0075` | 3697.460–3703.100 | available | О, О, короче короче, короче, и и и вы вы вы хотите хотите хотите его его его у у у у меня меня меня меня украсть украсть украсть с с с этой этой этой… |
| `dialogue-0076` | 3703.760–3713.000 | available | что Что, как? как Мили? Кажется, Кажется, все все идет идет от... отлично отлично. не Не говори говори, как как он он, а а я я впервые впервые вынул … |
| `dialogue-0077` | 3720.660–3724.700 | available | кстати там вообще другое мир это это оно это просто да геймер |
| `dialogue-0078` | 3725.480–3757.200 | available | Буквально буквально еще еще одно одно только только одно одно единственное единственное одолжение. одолжение Одно одно и и я ответ. отсюда Ага. Скажи… |
| `dialogue-0079` | 3757.440–3760.020 | available | Криминальный Криминальный криминал криминальный Криминал. Криминальный час. час час. час человек. Май! Ма! Ма! |
| `dialogue-0080` | 3761.060–3785.600 | available | Со за со Со Со Со своим своим своим своим пылесосом! пылесосом пылесосом! пылесосом пылесосом! пылесосом! Это Это Это это Это Это сейчас сейчас сейча… |
| `dialogue-0081` | 3787.900–3792.080 | available | Это Это Это глубоко. глубоко. глубоко. Нет, Нет. Нет. не Не очень. очень. Я Я чувствую, чувствую, чувствую, как как как как Как глубоко. глубоко. глу… |
| `dialogue-0082` | 3793.080–3804.240 | available | Приятель, Приятель, Приятель, Приятель, помоги помоги помоги помоги Помаги мне, мне, мне, мне, мне, мне, я я я я не я не не знаю, не не знаю знаю зна… |
| `dialogue-0083` | 3804.750–3807.420 | available | Танцевальный Танцевальный Танцевальный Танцевальный Танцевальный Танцевальный хит хит хит хит-пресидик хит фри. фреситики присидик присидик искочешец… |
| `dialogue-0084` | 3808.380–3813.920 | available | Хочешь? Хочешь? Хочешь? Какие-то Какие-то девские детские движения. движения. И еще я умею перчатку тануса. Его. |
| `dialogue-0085` | 3815.000–3816.000 | available | Щелк. |
| `dialogue-0086` | 3904.790–3915.790 | available | Никто не знает, кто этот парень, в голубой рубах. Но одно точно! Я заморочился насчет NPC и моего стиля игры. Эта игра даже не была под такое заточен… |
| `dialogue-0087` | 4284.130–4290.490 | available | Алло, я кажется, что-то нашел. Прочитал весь код парня, и там что-то есть. Даже сейчас. |
| `dialogue-0088` | 4403.870–4409.350 | available | Не мы дайте геройствовать, это скоро закончится. Конечно, все кроме тебя. |
| `dialogue-0089` | 4418.480–4421.000 | available | Это уже три звезды. Три звезды, это как у Георскихартов? |
| `dialogue-0090` | 4421.440–4429.160 | available | У тебя в голове что-то есть, вы не знаешь, у тебя. В этот банк думали, ты просто делать по правилам каждый божий день. Но ты что-то. |
| `dialogue-0091` | 4430.160–4434.840 | available | Нет, пожалуйста, вспомни это. Что вам от меня надо? И вообще откуда вы знаете мое имя? Надевай. |
| `dialogue-0092` | 4595.120–4600.580 | available | А то, что я скажу, наверное, будет мало понятно. понятно Или или Или совсем совсем совсем непонятно. непонятно. не понятно |
| `dialogue-0093` | 4602.220–4625.980 | available | а А А вам вам вам А вам не не не не надоело надоело надоело Быть быть быть быть всего всего всего всего всего Всего лишь лишь лишь лишь лишь фоном фо… |
| `dialogue-0094` | 4626.560–4627.500 | available | можно опустить... |
| `dialogue-0095` | 4703.900–4717.280 | available | Вы все растете! Я не хочу всю жизнь просто варить кофе! Я Я Я хочу хочу хочу сделать. сделать. сделать Капучино. Капучино! Капучино! Капучино. Что-то… |
| `dialogue-0096` | 4717.820–4729.140 | available | Если Если Если Если Если если Если я я я я я я смогу смогу смогу смогу смогу преодолеть преодолеть преодолеть преодолеть эту эту эту эту воду, воду, … |
| `dialogue-0097` | 4731.380–4735.700 | available | Мы Мы мы Мы Мы Мы всегда всегда всегда всегда всегда всегда делали. делали, делали делали, делали, делали, что что что что от от от от вас вас вас ва… |
| `dialogue-0098` | 4737.080–4740.000 | available | Я Я не не понимаю, понимаю, что что происходит, происходит! но мне нравится! |
| `dialogue-0099` | 4920.090–4924.050 | available | Сэр, сэр, я только уточню, это была команда Понеслась? |
| `dialogue-0100` | 5141.810–5154.610 | available | Цифр сказал бы лучше спасибо. Я должен сказать спасибо, да ты разбогател, украв нашу работу. Ты выбрал свою сторону, юный подобан. Пришла пора прибли… |
| `dialogue-0101` | 5154.970–5156.290 | available | Да, понял. |
| `dialogue-0102` | 5156.570–5157.730 | available | Бро. |
| `dialogue-0103` | 5158.010–5160.930 | available | И вот мой ответ. |
| `dialogue-0104` | 5208.500–5215.660 | available | Вышверните его. |
| `dialogue-0105` | 5217.710–5230.790 | available | Меня Меня выводят выводят из из защита. этой... Что Что происходит? происходит? происходит? Теперь Теперь Теперь все все на на тебе, тебе, все все на… |
| `dialogue-0106` | 5231.230–5232.470 | available | Я отправлюсь. |
| `dialogue-0107` | 5282.170–5286.220 | available | Коллеги, Коллеги, Коллеги, Коллеги, запомним запомним запомним запомним этот этот этот этот момент момент момент момент перед перед перед перед уволь… |
| `dialogue-0108` | 5294.720–5297.320 | available | Кэтчфрейз. Кэтчфрейз? |
| `dialogue-0109` | 5342.280–5346.320 | available | Он прямо как ты, только получше. Ха-ха-ха. |
| `dialogue-0110` | 5346.680–5347.280 | available | Раз? |
| `dialogue-0111` | 5348.040–5356.880 | available | Где-то в 100! Спасибо! Нет, это не комплимент! Ты это лучше не трогай его приятель! Хочешь его это не трогать? Ты же совсем не против, да? Я не твой … |
| `dialogue-0112` | 5527.660–5530.020 | available | Молодец, давай парень быстрее. |
| `dialogue-0113` | 5711.740–5724.420 | available | Привет! Привет! Иди дальше! Иди Иди без меня! меня! Я всю жизнь чего-то боялся! боялся! А А теперь теперь уже уже я не не боюсь. боюсь. боюсь. |
| `dialogue-0114` | 5724.620–5727.960 | available | Мне Мне так так Так жаль. жаль. жаль. жаль. А А А А мне мне мне мне нет. нет. нет. |
| `dialogue-0115` | 5730.720–5733.480 | available | Это Это Это был был был лучший лучший лучший день день день моей моей моей жизни. жизни. жизни. |
| `dialogue-0116` | 5734.080–5735.080 | available | Этот код |
| `dialogue-0117` | 5736.440–5738.240 | available | Вот считается считается с с нами. нами. |
| `dialogue-0118` | 6113.740–6114.820 | available | Видишь? |
| `dialogue-0119` | 6115.100–6116.660 | available | Не Не так так сложно. сложно. |
| `dialogue-0120` | 6117.180–6119.240 | available | А А что что будешь будешь делать делать сделать ты? ты? ты |
| `dialogue-0121` | 6119.980–6123.240 | available | Все, все Все, что что что не не не пожелаю. пожелаю. пожелаю Благодаря Благодаря благодаря тебе. тебе. тебе |
| `dialogue-0122` | 6123.980–6127.240 | available | Я я Я Я выскочил выскочил выскочил из из из наедены наиденной наизенных наезжены клии клей. кли. или. И и И ты ты ты тоже? тоже? тоже |
| `dialogue-0123` | 6129.580–6131.380 | available | Я я Я Я люблю люблю люблю люблю тебя, тебя тебя, тебя, Мили. мили Мили. Мили. |
| `dialogue-0124` | 6132.520–6136.340 | available | Может Может может быть, быть, быть я я я просто просто просто погнал. так так запрограммирован запрограммирован, но но ведь ведь кто-то кто-то |
| `dialogue-0125` | 6137.100–6139.240 | available | написал написал эту эту программу программу в в реальности. реальности |
| `dialogue-0126` | 6141.740–6142.900 | available | Я просто признание. |
| `dialogue-0127` | 6267.580–6280.700 | available | Не Не грусти, грусти, парень, парень, паренек. паренек. Что-то Что-то тебе тебе совсем совсем на на речи. речи. Я Я супер. супер. Можно Можно опустит… |
| `dialogue-0128` | 6281.220–6283.580 | available | Я Я просто... просто скучаю подругу. |
| `dialogue-0129` | 6284.660–6299.340 | available | Обычно мы с ним гуляли тут. Каждый день. Только он был в рубашке и Я говорил говорил членраздельно, женраздельно, понимаешь? понимаешь? Я Я могу могу… |
| `dialogue-0130` | 6299.900–6300.500 | available | О! |
| `dialogue-0131` | 6300.680–6301.340 | available | Парень? Парень? парень |
| `dialogue-0132` | 6304.700–6306.420 | available | Приятель? приятель Приятель? Нет! Нет! |
| `dialogue-0133` | 6306.600–6308.160 | available | О о боже боже мой, мой парень парень! |
| `dialogue-0134` | 6308.580–6309.500 | available | я думал я тебя потерял |
| `dialogue-0135` | 6351.660–6353.380 | available | Приятель я так скучал. |
| `dialogue-0136` | 6353.900–6355.300 | available | А где же банк? |

Возможные source-backed sequences:

- `dialogue-0001` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0002` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0003, dialogue-0004` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0005, dialogue-0006` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0007` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0008, dialogue-0009` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0010` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0011, dialogue-0012` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0013` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0014` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0015` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0016` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0017, dialogue-0018, dialogue-0019, dialogue-0020, dialogue-0021` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0022` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0023` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0024, dialogue-0025` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0026, dialogue-0027` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0028, dialogue-0029` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0030, dialogue-0031, dialogue-0032` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.
- `dialogue-0033` — relation `source_backed_temporal_or_visual`, theme `not_confirmed`, Director `NOT_PROVIDED`.

## Все 73 intervals

Обозначения: `speech_active` — ASR-positive evidence; `uncertain` — RMS activity без speech-specific/ASR proof; `crop/character` — техническая preflight evidence; theme — не подтверждён.

| # | Source interval | Speech | ASR / complete | Crop / character | Final exclusion reason |
|---:|---|---|---|---|---|
| 1 | `scene-0161` 413.000–414.000 | `speech_active` | 21 / dialogue-0007 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 2 | `scene-0289` 761.500–763.500 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 3 | `scene-0322` 843.000–844.000 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 4 | `scene-0372` 974.000–976.500 | `speech_active` | 40 / dialogue-0019 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 5 | `scene-0378` 987.000–989.500 | `speech_active` | 15 / dialogue-0020 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 6 | `scene-0382` 994.500–999.500 | `speech_active` | 54 / dialogue-0021 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 7 | `scene-0601::sub-1749.350-1750.000` 1749.350–1750.000 | `speech_active` | 5 / dialogue-0025 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 8 | `scene-0603` 1751.500–1752.500 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 9 | `scene-0605` 1754.500–1756.000 | `speech_active` | 9 / dialogue-0026 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 10 | `scene-0609` 1759.500–1760.500 | `speech_active` | 1 / dialogue-0027 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 11 | `scene-0680` 1924.500–1926.000 | `speech_active` | 24 / dialogue-0029 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 12 | `scene-0694::sub-1961.700-1962.700` 1961.700–1962.700 | `speech_active` | 29 / dialogue-0030 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 13 | `scene-0694::sub-1962.550-1963.550` 1962.550–1963.550 | `speech_active` | 20 / dialogue-0030 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 14 | `scene-0694::sub-1963.400-1964.400` 1963.400–1964.400 | `speech_active` | 16 / dialogue-0030 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 15 | `scene-0694::sub-1964.250-1965.250` 1964.250–1965.250 | `speech_active` | 26 / dialogue-0030 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 16 | `scene-0698` 1969.000–1970.500 | `speech_active` | 35 / dialogue-0030 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 17 | `scene-0701` 1973.500–1974.500 | `speech_active` | 10 / dialogue-0031 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 18 | `scene-0704::sub-1980.500-1981.500` 1980.500–1981.500 | `speech_active` | 15 / dialogue-0032 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 19 | `scene-0704::sub-1981.350-1982.350` 1981.350–1982.350 | `speech_active` | 4 / dialogue-0032 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 20 | `scene-0705::sub-1982.500-1983.500` 1982.500–1983.500 | `speech_active` | 13 / dialogue-0032 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 21 | `scene-0708::sub-1988.850-1989.850` 1988.850–1989.850 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 22 | `scene-0729::sub-2046.350-2047.350` 2046.350–2047.350 | `speech_active` | 2 / dialogue-0042 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 23 | `scene-0729::sub-2047.200-2048.200` 2047.200–2048.200 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 24 | `scene-0729::sub-2048.050-2049.050` 2048.050–2049.050 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 25 | `scene-0729::sub-2048.900-2049.900` 2048.900–2049.900 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 26 | `scene-1022::sub-3381.400-3382.400` 3381.400–3382.400 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 27 | `scene-1022::sub-3382.250-3383.250` 3382.250–3383.250 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 28 | `scene-1024::sub-3403.850-3404.850` 3403.850–3404.850 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 29 | `scene-1031::sub-3420.850-3421.850` 3420.850–3421.850 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 30 | `scene-1071` 3567.000–3570.000 | `speech_active` | 18 / dialogue-0062,dialogue-0063 | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 31 | `scene-1073::sub-3571.000-3572.000` 3571.000–3572.000 | `speech_active` | 12 / dialogue-0063 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 32 | `scene-1073::sub-3571.850-3572.850` 3571.850–3572.850 | `speech_active` | 7 / dialogue-0063 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 33 | `scene-1073::sub-3572.700-3573.700` 3572.700–3573.700 | `speech_active` | 6 / dialogue-0063 | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 34 | `scene-1073::sub-3573.550-3574.550` 3573.550–3574.550 | `speech_active` | 7 / dialogue-0063,dialogue-0064 | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 35 | `scene-1075` 3582.000–3585.500 | `speech_active` | 19 / dialogue-0064 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 36 | `scene-1093` 3646.500–3648.500 | `speech_active` | 19 / dialogue-0071 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 37 | `scene-1100` 3662.000–3665.000 | `speech_active` | 56 / dialogue-0072 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 38 | `scene-1106::sub-3672.000-3673.000` 3672.000–3673.000 | `speech_active` | 28 / dialogue-0072 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 39 | `scene-1106::sub-3672.850-3673.850` 3672.850–3673.850 | `speech_active` | 21 / dialogue-0072 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 40 | `scene-1112::sub-3684.200-3685.200` 3684.200–3685.200 | `speech_active` | 2 / dialogue-0072 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 41 | `scene-1114::sub-3687.000-3688.000` 3687.000–3688.000 | `speech_active` | 10 / dialogue-0073 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 42 | `scene-1114::sub-3687.850-3688.850` 3687.850–3688.850 | `speech_active` | 3 / dialogue-0073 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 43 | `scene-1114::sub-3688.700-3689.700` 3688.700–3689.700 | `speech_active` | 1 / dialogue-0073 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 44 | `scene-1114::sub-3689.550-3690.550` 3689.550–3690.550 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 45 | `scene-1114::sub-3690.400-3691.400` 3690.400–3691.400 | `speech_active` | 2 / dialogue-0074 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 46 | `scene-1114::sub-3691.250-3692.250` 3691.250–3692.250 | `speech_active` | 7 / dialogue-0074 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 47 | `scene-1114::sub-3692.100-3693.100` 3692.100–3693.100 | `speech_active` | 14 / dialogue-0074 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 48 | `scene-1115` 3694.500–3698.500 | `speech_active` | 25 / dialogue-0074,dialogue-0075 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 49 | `scene-1125` 3728.500–3729.500 | `speech_active` | 10 / dialogue-0078 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 50 | `scene-1132` 3744.000–3745.500 | `speech_active` | 36 / dialogue-0078 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 51 | `scene-1134` 3747.000–3748.000 | `speech_active` | 23 / dialogue-0078 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 52 | `scene-1136` 3750.500–3753.000 | `speech_active` | 44 / dialogue-0078 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 53 | `scene-1142` 3764.500–3766.000 | `speech_active` | 12 / dialogue-0080 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 54 | `scene-1155::sub-3802.350-3803.000` 3802.350–3803.000 | `speech_active` | 20 / dialogue-0082 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 55 | `scene-1349` 4426.000–4427.000 | `speech_active` | 4 / dialogue-0090 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 56 | `scene-1405::sub-4602.000-4603.000` 4602.000–4603.000 | `speech_active` | 15 / dialogue-0093 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 57 | `scene-1407` 4606.500–4608.500 | `speech_active` | 34 / dialogue-0093 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 58 | `scene-1409` 4609.500–4610.500 | `speech_active` | 12 / dialogue-0093 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 59 | `scene-1417::sub-4622.050-4623.050` 4622.050–4623.050 | `speech_active` | 17 / dialogue-0093 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 60 | `scene-1455` 4716.000–4717.000 | `speech_active` | 13 / dialogue-0095 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 61 | `scene-1457` 4718.500–4722.500 | `speech_active` | 53 / dialogue-0096 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 62 | `scene-1461` 4727.000–4729.000 | `speech_active` | 25 / dialogue-0096 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 63 | `scene-1664` 5216.500–5217.500 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 64 | `scene-1681::sub-5245.200-5246.000` 5245.200–5246.000 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 65 | `scene-1695` 5286.500–5288.000 | `speech_active` | 1 / — | confirmed / confirmed | not_selected_by_semantic_solver; ASR overlap exists but no complete utterance proof for this interval |
| 66 | `scene-1710::sub-5314.700-5315.700` 5314.700–5315.700 | `uncertain` | 0 / — | confirmed / confirmed | not_selected_by_semantic_solver; energy-only activity has no speech-specific or ASR proof and is uncertain |
| 67 | `scene-1888` 5721.500–5726.000 | `speech_active` | 12 / dialogue-0113,dialogue-0114 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 68 | `scene-1890` 5733.000–5735.500 | `speech_active` | 4 / dialogue-0115,dialogue-0116 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 69 | `scene-1935::sub-5855.200-5856.200` 5855.200–5856.200 | `uncertain` | 0 / — | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |
| 70 | `scene-1970` 6119.500–6123.000 | `speech_active` | 18 / dialogue-0121 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 71 | `scene-1984::sub-6269.500-6270.500` 6269.500–6270.500 | `speech_active` | 6 / dialogue-0127 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 72 | `scene-1989` 6282.500–6283.500 | `speech_active` | 1 / dialogue-0128 | confirmed / confirmed | not_selected_by_semantic_solver; complete utterance exists but no accepted thematic/editorial link is recorded |
| 73 | `scene-1997` 6299.000–6300.500 | `speech_active` | 4 / dialogue-0129,dialogue-0130 | confirmed / confirmed | not_excluded_by_solver; selected by the saved semantic timeline (technical selection only) |

## Достижимость 30 секунд и финальная граница

Существующий solver: r42 **290 frames / 9.667 с**, r46 **289 frames / 9.633 с**, target 900 frames; оба plan-only gate `BLOCKED`. 30 секунд существующими сохранёнными variants не достигаются.
Тематическая связь между найденными репликами и visual-only episodes в сохранённых данных не подтверждена; поэтому plan-only 900 кадров и реальный render в рамках этого audit не запускались. Старые MP4 и пользовательские данные не изменялись.

## Артефакты

- Полная машиночитаемая таблица: `docs/stage6e0_speech_detection_narrative_audit.json`.
- Этот отчёт: `docs/stage6e0_speech_detection_narrative_audit.md`.
