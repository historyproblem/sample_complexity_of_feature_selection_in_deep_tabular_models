# Инференс ResNet-50 после физического прунинга на CIFAR-10

## Диагностика во время очереди small4

Из корня серверного клона выполните одну команду. Она берёт скрипт из ветки на origin и использует существующую `.venv`. Очередь продолжает работать в своём checkout.

```bash
git fetch origin feature/resnet50-deployment-benchmark && (set -o pipefail; git show FETCH_HEAD:scripts/diagnose_pruning_runtime.py | .venv/bin/python - --pid 142087 | tee small4-runtime.json)
```

Снимок проверяет имя launcher, конфиг и идентичность PID на интервале наблюдения. В `target_process` находятся сведения о процессе small4, в `saved_search_loader_request` — запрос из сохранённого YAML для `hard_4pp`. В `diagnostic_python_process` приведены версии библиотек и настройки **нового** интерпретатора. Счётчик `Threads` в `/proc` включает служебные потоки. Число дочерних `pt_data_worker` зависит от фазы работы DataLoader. Фактические настройки загрузчиков и PyTorch-пулов старого процесса могут остаться неизвестными. Утилизация в двух снимках `nvidia-smi` относится ко всему GPU. UUID позволяет сопоставить карту с видимым compute PID. Загрузку данных проверяйте повторяемым сравнением двух путей ниже.

## Что уже измерено

После физического удаления каналов модель содержит меньшие тензоры весов. В recovery сравниваются инициализация унаследованными весами (`inherited`) и обучение той же архитектуры с нуля (`scratch`). В серверном логе завершённой серии `pruning_stochastic_inheritance4_20261201` есть отдельный таймер `validating selected frozen deployment` для каждого checkpoint после recovery. В каждом проходе 5 000 validation-изображений, batch 128, последний batch 8. Таймер округлён до 0,1 с. Внутри интервала находятся перенос модели на устройство, итерация загрузчика, перенос изображений и меток, forward, cross-entropy, проверки конечности и подсчёт правильных ответов. Карточка GPU в логе отсутствует.

| Профиль | Физические параметры | Медиана validation в search, с (60 эпох) | Медиана validation в inherited recovery, с (90 эпох) | Выбранный inherited, с | Выбранный scratch, с |
| --- | ---: | ---: | ---: | ---: | ---: |
| `compact_7m` | 9 080 879 | 2,52 | 2,05 | 2,1 | 2,1 |
| `middle_9m` | 21 362 688 | 2,59 | 2,17 | 2,2 | 2,2 |
| `middle_12m` | 16 678 066 | 2,64 | 2,16 | 2,2 | 2,4 |
| `large_18m` | 20 653 412 | 2,63 | 2,20 | 2,3 | 2,4 |

У двух крайних по размеру inherited-моделей число параметров различается в 2,35 раза, а один полный frozen validation занял 2,1 и 2,2 с. Этой точности и одного прохода на checkpoint недостаточно для выбора GPU-оптимизации. В присланной первой эпохе **другой** серии, small4, 68,45 с ушло на обучение search и 2,34 с на его validation. Таймингов одиночного запроса и CUDA Events в этих логах нет. SHA-256 исходного лога inheritance4 — `39eed7915cf4b90be4b22d957b9377e7b093a912c1822fb929480f9df80eabfe`.

## Локальная проверка на реальных изображениях

Архивный `gap_0025_005pp/inherited`, физический checkpoint эпохи recovery 88, 9 053 329 параметров. Измерено на CPU Apple M3, macOS arm64, PyTorch 2.8.0, FP32, 4 intra-op, 8 inter-op, 0 workers. Для каждой формы выполнены 3 вызова прогрева и 3 повтора по 8 последовательных батчей. p50 — медиана времени на батч. Пропускная способность измерена отдельными проходами. Качество проверено на всех 5 000 изображениях validation с тем же порядком и нормализацией, что и при обучении.

| Batch | Layout | Forward p50, мс | Полный путь p50, мс | Forward, изобр./с | Полный путь, изобр./с | Validation top-1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `contiguous` | 5.94 | 6.08 | 168.1 | 165.5 | 4712/5000 |
| 1 | `channels_last` | 9.54 | 9.58 | 97.7 | 105.2 | 4712/5000 |
| 128 | `contiguous` | 4101.76 | 4331.88 | 34.2 | 31.7 | 4712/5000 |
| 128 | `channels_last` | 3733.39 | 4119.94 | 36.1 | 34.0 | 4712/5000 |

При batch 1 отношение throughput полного пути `channels_last / contiguous` составило 0.64×. Расхождений top-1 относительно FP32 contiguous — 0 из 5000, максимальное |Δlogit| — 7.63e-05.

При batch 128 отношение throughput полного пути `channels_last / contiguous` составило 1.07×. Расхождений top-1 относительно FP32 contiguous — 0 из 5000, максимальное |Δlogit| — 0.

Для одиночного запроса на этом CPU выбор по замерам — `contiguous`. При batch 128 три повтора дали 27.7–33.8 изобр./с для `contiguous` и 32.6–39.8 для `channels_last`. Диапазоны пересекаются. Выигрыш в 7% по медиане требует повторной проверки перед сменой формата для больших батчей.

Эти отношения относятся к одному локальному CPU и одной архитектуре. У CUDA другие kernels, правила выбора алгоритмов и стоимость передачи входов. Для серверного small4 нужен отдельный baseline и парный кандидат на той же GPU.

SHA-256 локального checkpoint — `7ab27e43ad8be33c53554cb9e9eb5e1acabe9e60fe3525baff3d763e5de28f3d`. Аргументы воспроизведения — `--device cpu --workers 0 --threads 4 --batch-sizes 1 128 --warmup 3 --steps 8 --repeats 3`. Для парного запуска добавлены `--channels-last` и `--baseline` с путём к первому `benchmark.json`.

## Остановка PID 142087 и checkout ветки бенчмарка

В серверном клоне из корня репозитория запустите остановку только процесса `142087`. Сохраните обновлённый bundle в `/tmp/small4-pid142087-benchmark.bundle`.

```bash
(
  set -euo pipefail
  git fetch /tmp/small4-pid142087-benchmark.bundle feature/resnet50-deployment-benchmark
  git show FETCH_HEAD:scripts/stop_small4_and_benchmark.sh | bash -s -- --stop-only
)
```

Сценарий проверяет владельца, каталог, launcher и конфиг small4 указанного PID. На Linux сигнал `SIGTERM` адресуется через дескриптор процесса (`pidfd`), затем до 180 секунд ожидается выход того же процесса. Если PID исчез, другой запуск не подставляется. Если PID принадлежит другой команде, скрипт отказывается отправлять сигнал. При таймауте принудительного завершения нет. Флаг `--stop-only` завершает сценарий до checkout, установки зависимостей и запуска бенчмарка. Команда с `OmegaConf.load()` и чтением `/proc/142087` показывает параметры процесса и сама обучение не запускает.

Для согласованного совмещённого запуска замените `bash -s -- --stop-only` на `bash`. После остановки целевого PID этот режим проверяет, не остался ли другой launcher small4 текущего пользователя в данном клоне. Если такой PID есть, сценарий печатает его и прекращает запуск бенчмарка. Сигнал получает только подтверждённый PID `142087`.

При первом запуске `git checkout -b` создаёт ветку из полученного коммита. При повторном `git checkout` выбирает существующую ветку и `git merge --ff-only` обновляет её. Затем сценарий устанавливает стандартные зависимости в `.venv` и печатает, какой checkpoint выбран. Он берёт `hard_4pp/inherited`, если на диске есть `deployment.pt`, `branch_state.json` и `resolved_config.yaml`. Запасной вариант — ранее завершённый `compact_7m/inherited` из `pruning_stochastic_inheritance4_20261201`. Сам бенчмарк проверяет содержимое, хеши и завершение recovery. Если обоих комплектов нет, запуск прекращается.

## Готовый конфиг для small4

В свободное окно после checkout ветки и установки зависимостей запустите весь профиль из корня серверного клона. Конфиг `configs/evaluation/resnet50_small4_inference.yaml` выбирает `hard_4pp/internal/recovery/inherited/deployment.pt` и полную validation на 5 000 изображениях.

```bash
.venv/bin/python scripts/run_resnet_inference_benchmark.py --config configs/evaluation/resnet50_small4_inference.yaml
```

Сначала выполняются два базовых замера строгого FP32 с обычным порядком расположения данных (`contiguous`), при батчах 1 и 128. Затем для каждой формы проверяется `channels_last`, а для батча 1 отдельно — `torch.compile(mode="reduce-overhead")` в исходном `contiguous`. В паре одинаковы checkpoint, изображения, precision, число workers и параметры измерения. Для батча 1 установлено 0 workers, для 128 — 2. Для каждого режима заданы 8 прогревочных вызовов, 24 батча на проход и 5 повторов. Результат `torch.compile` зависит от устройства и установленного компилятора. Затраты на первый вызов и прогрев сохранены отдельно от времени инференса. Каждый режим стартует в отдельном Python-процессе.

Каждый запуск создаёт каталог `outputs/benchmarks/resnet50_small4_inference/<UTC>/` с копией конфига и подкаталогами `eager_b1`, `eager_b128`, `channels_last_b1`, `channels_last_b128`, `compiled_b1`. В каждом завершённом подкаталоге сохраняются `benchmark.json` со всеми повторами и `results.md` с таблицей. Если последний режим упадёт при компиляции, результаты предыдущих четырёх останутся в этом каталоге. Флаг `--dry-run` печатает все команды без замеров. Если `hard_4pp` ещё не завершил recovery, путь к другому завершённому `deployment.pt` можно передать один раз через `--checkpoint` для всей серии.

## Базовый замер на сервере

Выполните этот блок в свободное окно после завершения очереди. Он переключает код и устанавливает зависимости в `.venv`. Для первого замера выбран `hard_4pp/inherited` по порядку запуска. Если очередь ещё не выпустила этот артефакт, в свободное окно можно явно выбрать уже завершённый `outputs/runs/pruning_stochastic_inheritance4_20261201/compact_7m/internal/recovery/inherited/deployment.pt` и использовать этот же файл во всех сравнениях.

```bash
(
  set -eu
  git fetch origin
  git switch feature/resnet50-deployment-benchmark
  git pull --ff-only
  test -x .venv/bin/python || python3 -m venv .venv
  .venv/bin/python -m pip install --no-cache-dir -r requirements.txt
  ckpt=outputs/runs/pruning_stochastic_inheritance_small4_20261202/hard_4pp/internal/recovery/inherited/deployment.pt
  out=outputs/benchmarks/small4_hard4_inherited
  .venv/bin/python scripts/benchmark_resnet_deployment.py --checkpoint "$ckpt" --data data \
    --batch-sizes 1 --workers 0 --output "$out/fp32_b1"
  .venv/bin/python scripts/benchmark_resnet_deployment.py --checkpoint "$ckpt" --data data \
    --batch-sizes 128 --workers 2 --output "$out/fp32_b128"
)
```

Каждый новый каталог получает `results.md` и `benchmark.json`. Повторный запуск требует нового имени вывода. Нужны `deployment.pt`, соседний `branch_state.json`, `resolved_config.yaml` родительской папки recovery и распакованный CIFAR-10 в `data/cifar-10-batches-py`. Скрипт проверяет веса, маску, архитектуру, training ledger, конфиг и хеш разбиения. Для сравнения качества используется та же validation-часть исходной обучающей выборки, в том же порядке и с нормализацией проекта. Вызов `eval()` замораживает BatchNorm, `inference_mode()` отключает autograd. Модель выдаёт логиты; сравнение с метками выполняется отдельно от замера скорости.

- **Latency одного запроса.** При `batch=1, workers=0` CPU выполняет preprocessing данного изображения внутри вызова. Сравните p50/p95 forward на заранее размещённых входах с задержкой до готовых логитов. Это медиана и 95-й процентиль времени на батч. Для многопроцессного загрузчика часть обработки следующего batch может завершиться заранее. Время первого batch включает создание итератора и, при обычных workers, запуск процессов.
- **Throughput.** При `batch=128` используйте медиану изображений/с за несколько повторений. Для resident forward входы уже в памяти GPU, время измерено CUDA Events. Полный путь использует DataLoader, CPU transforms, копирование и forward. Синхронизация завершает интервал. В JSON есть сырые повторы и отдельная скорость с учётом старта итератора. Старт сервиса, сеть и выгрузка предсказаний на CPU находятся за границей замера.
- **Память и прогрев.** Сверяйте peak allocated/reserved, объём заранее размещённых входов GPU и первый синхронный вызов. Для `torch.compile` учитывайте создание обёртки, первый forward и прогрев каждой формы. Таймер первого вызова кандидата начинается после контрольного FP32-прохода в том же процессе. PyTorch-allocator учитывает свои буферы; общую занятую VRAM показывает диагностика. Уже прогретый дисковый кеш компилятора может снизить стоимость повторного запуска.

## Следующий опыт определяется результатом

Сравнивайте один кандидат с базой для той же формы. Пример для `channels_last` на throughput-пути, из корня сервера после базового замера.

```bash
ckpt=outputs/runs/pruning_stochastic_inheritance_small4_20261202/hard_4pp/internal/recovery/inherited/deployment.pt
out=outputs/benchmarks/small4_hard4_inherited
.venv/bin/python scripts/benchmark_resnet_deployment.py --checkpoint "$ckpt" --data data \
  --batch-sizes 128 --workers 2 --channels-last \
  --baseline "$out/fp32_b128/benchmark.json" --output "$out/channels_last_b128"
```

| Наблюдение | Следующая проверка | Решение |
| --- | --- | --- |
| GPU-only и полный путь близки по throughput | `--channels-last` при FP32. Затем один поддерживаемый precision на той же форме | Сравнить throughput, p95, FP32 logits и validation. Выбирать precision с учётом допустимой пользователю потери качества |
| Полный путь заметно медленнее resident forward, долго возвращается `next(loader)` | На том же checkpoint и batch проверить `--workers 0` против 2. Только при наличии CPU-бюджета проверить другое число workers или `--threads N` отдельным запуском | Сопоставить разброс, CPU quota/affinity и загрузку GPU. Запас ядра нужен основному процессу |
| Дороги копирование или запуск загрузчика | При CUDA baseline уже использует pinning. Сначала добавить `--non-blocking`, либо отдельно проверить `--no-pin-memory`. Если дорог первый batch повторных проходов, включить `--persistent-workers` | Короткий одиночный проход редко окупает persistent workers. `--prefetch-factor` менять только при видимых простоях с учётом RAM и `/dev/shm` |
| Важна задержка `batch=1`, eager forward лидирует в затратах | `--compile` на фиксированной форме, затем `--compile --compile-mode reduce-overhead` при признаках затрат на запуск kernels | Проверять first-call, прогрев, VRAM и steady p95. CUDA Graphs в `reduce-overhead` зависят от backend и совместимости модели; сам флаг не подтверждает capture |

Одно нормализованное изображение `3 × 32 × 32` в FP32 занимает 12 КиБ, batch 128 — 1,5 МиБ. При batch=1 сравнение с `workers=0` включает CPU-преобразование конкретного запроса. При batch=128 предзагрузка может скрыть эту работу за вычислением предыдущего batch. Если GPU-only ускорился, а полный путь остался в пределах разброса, проверьте ожидание `next(loader)` и передачу перед дальнейшей оптимизацией свёрток.

Для `--precision tf32` требуются подходящие Tensor Cores поколения Ampere или новее. Для `bf16` скрипт проверяет нативную поддержку устройства. Для `fp16` у карт одного семейства могут различаться выгода и доступные ускорители. Сначала прочитайте имя/compute capability и результаты FP32. Поле `conv_in_out_channels` показывает реальные формы. В отдельном архивном физическом checkpoint `gap_0025_005pp/inherited` (9 053 329 параметров) только 4 из 32 внутренних ширин кратны 8. У 8 из 53 свёрток одновременно кратны 8 входная и выходная ширины. Из 0,811 млрд Conv/Linear MAC на группу блоков `layer3` приходится 0,363 млрд, на `layer4` — 0,044 млрд. Такая неоднородность объясняет, зачем измерять layout и precision на каждой выбранной архитектуре. Формы small4 нужно брать из собственного JSON. [Руководство NVIDIA по свёрткам](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html)

Для строгой FP32-базы отключён TF32 для cuDNN и matmul. Для FP16/BF16 применяется autocast. В JSON сравните число верных ответов, расхождения top-1, CE, среднюю/максимальную ошибку логитов. Можно явно сократить `--quality-samples` при отладке, затем повторить выбранный вариант и базу на полной validation. Для выбора режима учитывайте разброс нескольких повторений и полезную метрику сервиса. При выигрыше `d` секунд на batch и дополнительных затратах старта `C` секунд ориентир окупаемости — `C / d` batch при `d > 0`. Допустимый бюджет потери accuracy задаёт владелец эксперимента. [PyTorch 2.6 CUDA](https://docs.pytorch.org/docs/2.6/notes/cuda.html) · [DataLoader](https://docs.pytorch.org/docs/2.6/data.html) · [Autocast](https://docs.pytorch.org/docs/2.6/amp.html)

Версия 2.6 относится к `requirements.txt` серверной ветки. Установленные версии нужно взять из `small4-runtime.json` и из `benchmark.json` после установки. Если версии различаются, документацию и интерпретацию выбирайте для среды измерения.
