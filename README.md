# AntRecognition v0.3 — Rust

Классификатор видов муравьёв для Ryzen 5 7535HS, 8 ГБ RAM и RTX 2050 4 ГБ VRAM. Весь исполняемый алгоритм, подготовка данных, обучение, оценка и предсказание написаны на Rust. Python и LibTorch не требуются.

Первая обученная модель распознаёт **10 видов** по боковым макрофотографиям отдельных музейных экземпляров. В [models/first](models/first) лежат обученная голова, конфигурация, история обучения и результаты. В [test-images](test-images) лежат 50 тестовых PNG по 512 × 512 и [ключ с ответами](test-images/labels.csv). На полевых снимках, других ракурсах и видах за пределами этих десяти качество не измерялось.

**Проверка по сохранённым PNG** — 48 из 50 верных ответов (96%), macro-F1 0,960. На каждый вид приходится пять тестовых снимков. В [описании модели](models/first/README.md) доступны результаты по видам и обе ошибки. Для каждого рода выбран только один вид.

## Быстрый старт

Потребуются Rust stable, системный линковщик и curl. Команды одинаковы в PowerShell и Linux. Запускай из корневой папки проекта.

```sh
cargo build --release --locked
cargo run --release --locked -- setup
cargo run --release --locked -- predict --model models/first --image test-images/ant_001.png
cargo run --release --locked -- test --model models/first --images test-images
```

Команда `setup` один раз скачивает зафиксированную версию ResNet-18 в `models/first/encoder.safetensors` и проверяет SHA-256. При повторном запуске она проверяет уже скачанный файл. После этого распознавание работает офлайн. При переносе готовой модели скопируй всю папку вместе с encoder. Кеши и модели версии 0.2 с входом 224 × 224 несовместимы с версией 0.3.

Команда `test` использует файлы из `labels.csv`, сверяет хеши и выводит метрики и предсказание для каждого файла. Итог считается по первому кандидату независимо от порога принятия. Для своей фотографии передай путь через `predict --image`. Пример работы с порогом приведён ниже.

## Как повторить обучение первой модели

[Зафиксированное разделение](data/first.csv) содержит по 30 независимых экземпляров каждого вида. Из них 20 использованы для обучения, 5 для выбора эпохи, 5 для теста. В набор вошли фотографии [AntWeb](https://doi.org/10.15468/wqmjjt). Источник каждой фотографии, автор и лицензия указаны в CSV. Во время обучения добавляются отражения только для train.

```sh
cargo run --release --locked -- setup --training
cargo run --release --locked -- --threads 6 cache --manifest data/first.csv --weights models/first/encoder.safetensors --output cache-first --batch 2
cargo run --release --locked -- train --cache cache-first --output runs-first --epochs 100 --patience 18 --learning-rate 0.003 --batch 32 --seed 42
cargo run --release --locked -- evaluate --cache cache-first --model runs-first --split test
cargo run --release --locked -- export-test --manifest data/first.csv --output test-copy
```

Флаг `--training` скачивает 300 исходных JPEG в `data/originals` и сверяет контрольные суммы. Если исходник на сервере изменился, загрузка остановится с ошибкой. Каталоги вывода должны быть новыми. `export-test` берёт только строки test и сохраняет те же пиксели, которые получает модель перед нормализацией. Восстанавливать исходные JPEG для запуска готовой модели не требуется.

## Алгоритм

1. Прочитать CSV с фотографиями, видовыми метками и идентификаторами экземпляров.
2. Разделить экземпляры каждого вида приблизительно на 70% train, 15% val и 15% test с seed 42.
3. Проверить целостность файлов, повторяющиеся фотографии, одинаковые декодированные пиксели и пересечение экземпляров между выборками.
4. Учесть EXIF orientation, преобразовать в RGB, вписать изображение в 512 × 512 без обрезки и искажения пропорций, дополнить полями и нормализовать по ImageNet.
5. Пропустить фотографии через замороженный **ResNet-18 ImageNet** без последнего слоя и сохранить 512 признаков каждой фотографии на диск. Для train добавить горизонтально отражённую копию. Для val и test оставить исходный ракурс.
6. Обучить линейный слой 512 → число видов с cross-entropy и AdamW на CPU. Перемешивать train на каждой эпохе. Выбирать checkpoint по максимальному validation macro-F1, при равенстве — по меньшему validation loss.
7. Для первого запуска остановиться после 18 эпох без улучшения или после 100 эпох. Стандартные значения CLI для новых опытов — 7 и 40. Test не участвует в выборе checkpoint.
8. Для новой фотографии повторить обработку и извлечение признаков, загрузить лучшую голову и вывести top-5 softmax scores в JSON.

Это классификация одного уже выделенного муравья в кадре. Данных и разрешения должно хватать для различения видов: резкие макрофото, желательно одинаковая каста и сопоставимые ракурсы. Кадры с несколькими насекомыми требуют предварительного выделения объекта.

## Настройки под ноутбук

| Настройка | Значение | Назначение |
|---|---:|---|
| Encoder | ResNet-18, frozen, FP32 | Предобученные признаки без графа обучения основной сети |
| Изображение | 512 × 512 | Пропорциональное масштабирование с полями |
| Encoder batch | 2 | Осторожная исходная настройка для 4 ГБ VRAM |
| Head batch | 32 | На CPU обрабатываются признаки, а не фотографии |
| CPU threads | 4 | Ограничение общего Rayon thread pool |
| Cargo jobs | 2 | Меньше одновременно работающих компиляторов |
| Image decode | Последовательно | Нет очереди декодированных фотографий в RAM |
| Признаки | На диске, FP32 | 2048 байт на запись, batch читается по необходимости |
| Train augmentation | Один horizontal flip | Дополнительный проход encoder только при создании cache |
| Head optimizer | AdamW, lr 0.001, decay 0.0001 | Обучается только небольшая линейная голова |
| Seed | 42 | Повторяемое разделение, инициализация и порядок train |

Для 10 видов голова содержит 5130 обучаемых параметров. Для 10 000 исходных фотографий, из которых 7000 в train, cache с отражениями занимает примерно 33.2 MiB плюс JSON-метаданные. Encoder занимает около 45 MiB на диске и копируется в cache и в папку модели, чтобы результат можно было переносить и использовать офлайн.

В RAM находятся текущий batch фотографий, веса encoder и метаданные manifest/cache. Число метаданных растёт с размером датасета. Все фотографии и все признаки одновременно в память не загружаются. Decoder ограничен 8192 пикселями по каждой стороне и 128 MiB разрешённых выделений. При нехватке VRAM используй encoder batch 1.

Сохранение признаков убирает повторные проходы encoder на последующих эпохах. Обратная сторона — эта версия не дообучает свёрточные слои. ResNet-18 выбран как готовый проверяемый Rust encoder с совместимыми предобученными весами. Он тяжелее MobileNetV3-Small из Python v0.1. Прирост точности и время работы на твоём ноутбуке пока не измерены.

## Сборка в Windows

Установи [Rust stable через rustup](https://rustup.rs/) и Visual Studio Build Tools с компонентом Desktop development with C++. Открой Developer PowerShell с доступным MSVC toolchain.

```powershell
git clone --branch ant-cv-v0.3-trained https://github.com/Mukhammadjon-O/AntRecognition_Computer-Vision-project.git
cd AntRecognition_Computer-Vision-project
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --locked
.\target\release\ant-cv.exe --help
```

`target-cpu=native` применяй при сборке на своём ноутбуке: компилятор сможет использовать инструкции его Ryzen. Для переноса бинарника на другой процессор собирай без этой переменной. Ограничение двух Cargo jobs уже записано в `.cargo/config.toml`.

### RTX 2050

Для CUDA-сборки дополнительно нужны NVIDIA driver, совместимый CUDA Toolkit с `nvcc` и поддерживаемый этим Toolkit MSVC compiler. Одного драйвера недостаточно. Используй, например, CUDA Toolkit 12.6. Наличие и версии проверь командами:

```powershell
nvidia-smi
nvcc --version
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
```

Для RTX 2050 ожидается compute capability 8.6. В переменной сборки точка не используется:

```powershell
$env:CUDA_COMPUTE_CAP = "86"
cargo build --release --locked --features cuda
```

Флаг `--device cuda` используется для `cache`, `predict` и `test`. `train` и `evaluate` намеренно работают на CPU с сохранёнными признаками: матрица головы слишком мала, чтобы оправдывать её отдельную передачу в GPU. CUDA-сборка не требует Python. Опциональная сборка `--features cudnn` дополнительно требует установленный cuDNN. Базовая CUDA-сборка его не требует.

CPU-сборка работает с `--device cpu`. Запрос `--device cuda` в CPU-сборке выдаст ошибку. Автоматического скрытого переключения устройства нет.

## Веса для отдельного эксперимента

Скачай safetensors encoder из репозитория, используемого официальным примером Candle. URL зафиксирован на конкретной ревизии:

```powershell
New-Item -ItemType Directory -Force weights | Out-Null
curl.exe -fL "https://huggingface.co/lmz/candle-resnet/resolve/cd40f1af03f724a924d924e47cdc83da13aae32d/resnet18.safetensors" -o weights/resnet18.safetensors
(Get-FileHash weights/resnet18.safetensors -Algorithm SHA256).Hash.ToLower()
```

Ожидаемый SHA-256:

```text
694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81
```

## Собственные данные

Создай `data/raw.csv` по примеру [data/raw.example.csv](data/raw.example.csv). Пути внутри CSV считаются относительно самого CSV. Заполни реальные specimen IDs, ссылки на источники и лицензии фотографий. Подробности — в [data/README.md](data/README.md).

Данные не скачиваются автоматически. Несколько фотографий одного экземпляра должны иметь одинаковый `specimen_id`. Идентификатор должен быть уникален во всём manifest, например с префиксом источника. Изображения одной серии без точного specimen ID также группируй по серии, чтобы уменьшить утечку.

Технический минимум — три независимых экземпляра каждого вида: по одному в каждую выборку. Для оценки качества этого недостаточно. Практическая первая цель — около 100 независимых экземпляров на вид с разнообразием фонов и съёмки. Выбирай десять видов, для которых доступны достоверно размеченные фотографии с допустимыми условиями использования.

```powershell
.\target\release\ant-cv.exe prepare --input data/raw.csv --output data/manifest.csv
.\target\release\ant-cv.exe cache --manifest data/manifest.csv --weights weights/resnet18.safetensors --output cache --device cuda --batch 2
```

Для CPU замени `--device cuda` на `--device cpu`. Если разделение уже сделано вручную, передай в `cache` manifest с колонками `path,species,specimen_id,split`, где `split` равен `train`, `val` или `test`. `prepare` принимает только данные без назначенных splits. В каждой выборке должны присутствовать все виды.

`prepare` записывает абсолютные пути и SHA-256 исходных файлов. После переноса данных на другой компьютер подготовь manifest заново. `cache` повторно проверяет хеши, чтобы не использовать незаметно изменённые фотографии.

Точные дубликаты файлов и декодированных пикселей отклоняются во всех выборках. Изменённый размер, кадрирование и другие почти одинаковые снимки автоматически не обнаруживаются: их нужно связать specimen/session ID и проверить вручную.

## Обучение и оценка

Создай родительскую папку `runs`, затем выбери новую папку для каждого эксперимента:

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
.\target\release\ant-cv.exe train --cache cache --output runs/v0.3 --epochs 40 --batch 32 --learning-rate 0.001 --patience 7
.\target\release\ant-cv.exe evaluate --cache cache --model runs/v0.3 --split test > runs/v0.3/test_metrics.json
.\target\release\ant-cv.exe predict --model runs/v0.3 --image "C:/Photos/ant.jpg" --device cuda --top-k 5 --threshold 0.6
```

В CPU-варианте `predict` используй `--device cpu`. JSON идёт в stdout, прогресс — в stderr. Для нового опыта укажи, например, `runs/v0.3-b`. Существующие папки cache/model отклоняются. Неудачное создание cache может оставить неполную папку: удали её вручную или выбери новый путь. Возобновления прерванного cache/train в v0.3 нет.

В папке модели сохраняются `head.safetensors`, `encoder.safetensors`, `model.json`, `config.json` и `history.json`. Для переноса модели скопируй всю папку. В ней находятся классы, обработка изображения, SHA-256 encoder, выбранная эпоха и validation metrics. Test-метрики выводятся отдельной командой.

Метрики: loss, accuracy, balanced accuracy, macro-F1, F1 каждого класса и confusion matrix. Порядок классов записан в `model.json`. Строки confusion matrix — реальные метки, столбцы — предсказанные.

Порог 0.6 — исходная эвристика, которую можно подбирать только по validation. При score ниже порога JSON содержит `accepted: false` и `scientific_name: null`, но сохраняет кандидатов. Softmax score не является калиброванной вероятностью. Порог не гарантирует распознавания неизвестного вида или отсутствия муравья: классификатор может уверенно ошибаться на таких кадрах. Для серьёзного применения нужны отдельная проверка неизвестных классов и калибровка. Латинские названия берутся из меток датасета. Английские названия и таксономическая база относятся к следующему этапу проекта.

## Linux

Нужны Rust и системный C/C++ linker. CUDA-сборка дополнительно использует NVIDIA driver и CUDA Toolkit. Команды для своего набора после клонирования приведены ниже.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
mkdir -p weights runs
curl -fL "https://huggingface.co/lmz/candle-resnet/resolve/cd40f1af03f724a924d924e47cdc83da13aae32d/resnet18.safetensors" -o weights/resnet18.safetensors
sha256sum weights/resnet18.safetensors
target/release/ant-cv prepare --input data/raw.csv --output data/manifest.csv
target/release/ant-cv cache --manifest data/manifest.csv --weights weights/resnet18.safetensors --output cache --device cpu --batch 2
target/release/ant-cv train --cache cache --output runs/v0.3
target/release/ant-cv evaluate --cache cache --model runs/v0.3 > runs/v0.3/test_metrics.json
target/release/ant-cv predict --model runs/v0.3 --image ant.jpg --device cpu
```

Для сборки и использования GPU:

```bash
CUDA_COMPUTE_CAP=86 RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --features cuda
```

После этого замени `--device cpu` на `--device cuda` у `cache` и `predict`. Ограничение CPU threads можно менять глобальным флагом, например `ant-cv --threads 2 train ...`.

## Проверки

```text
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Тесты проверяют разделение по экземплярам, воспроизводимость, отбрасывание утечек и дубликатов, обработку изображений, известную confusion matrix, устойчивость softmax, обучение и загрузку головы на десяти синтетических классах, повреждённый cache и запрет перезаписи папки запуска.

Отдельный интеграционный тест использует настоящий предобученный encoder и синтетические картинки. Он проверяет декодирование → извлечение признаков → cache → обучение → сохранение → загрузку → оценку → предсказание. В обычном `cargo test` этот тест пропускается, чтобы не требовать загрузки весов.

```powershell
$env:ANT_CV_TEST_ENCODER = (Resolve-Path weights/resnet18.safetensors).Path
$env:RAYON_NUM_THREADS = "4"
cargo test --locked --release pretrained_encoder_pipeline -- --ignored --nocapture
```

```bash
ANT_CV_TEST_ENCODER="$PWD/weights/resnet18.safetensors" RAYON_NUM_THREADS=4 cargo test --locked --release pretrained_encoder_pipeline -- --ignored --nocapture
```

Синтетические тесты проверяют работоспособность алгоритма, а не качество классификации реальных видов. CUDA и Windows требуют проверки на соответствующем оборудовании. Их команды и CI-проверка CPU для Windows включены в проект.

## Источники

- [Candle 0.9.1: ResNet implementation](https://github.com/huggingface/candle/blob/0.9.1/candle-transformers/src/models/resnet.rs).
- [Candle 0.9.1: официальный пример с предобученными весами](https://github.com/huggingface/candle/blob/0.9.1/candle-examples/examples/resnet/main.rs).
- [Candle: установка CUDA](https://huggingface.github.io/candle/guide/installation.html).
- [Candle 0.9.1: AdamW](https://github.com/huggingface/candle/blob/0.9.1/candle-nn/src/optim.rs).
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [AntWeb](https://www.antweb.org/) — источник фотографий. [Записи GBIF](https://doi.org/10.15468/wqmjjt) содержат сведения об авторах, экземплярах и лицензиях.

Исходный [plan.md](plan.md) сохранён. Его Python-стек описывает первоначальное направление. Исполняемая реализация v0.3 в этой ветке использует Rust + Candle.
