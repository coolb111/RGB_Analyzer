# RGB Personality MVP

MVP-проект для анализа изображений по RGB-признакам: пользователь загружает отдельное изображение или ZIP-архив с изображениями, backend рассчитывает цветовые признаки, а frontend отображает интерпретируемый результат и экспериментальные диаграммы.

Проект предназначен для демонстрации подхода к извлечению признаков из изображений и проверки связи RGB-характеристик с факторами Big Five / OCEAN. Оценка личностных особенностей в MVP не является психологической диагностикой.

## Возможности

### Анализ одного изображения

- загрузка изображения через интерфейс;
- предпросмотр выбранного файла;
- расчёт RGB-признаков:
  - `mean_r`, `mean_g`, `mean_b`;
  - `std_r`, `std_g`, `std_b`;
  - `brightness`;
  - `contrast`;
  - `saturation`;
  - `dark_pixel_ratio`;
  - `bright_pixel_ratio`;
  - `dominant_channel`;
- формирование краткого текстового итога;
- расчёт демонстрационных значений по шкалам:
  - `O_model`;
  - `C_model`;
  - `E_model`;
  - `A_model`;
  - `N_model`.

### Анализ ZIP-архива

ZIP-архив может содержать изображения и, при необходимости, один CSV-файл с результатами тестирования.

При обработке ZIP-архива backend формирует CSV со строкой на каждое изображение:

```text
photo_name;mean_r;mean_g;mean_b;std_r;std_g;std_b;brightness;contrast;saturation;dark_pixel_ratio;bright_pixel_ratio;dominant_channel;O_model;C_model;E_model;A_model;N_model;O_test;C_test;E_test;A_test;N_test
```

Если внутри ZIP есть CSV с результатами тестирования, сайт сопоставляет его с изображениями по `photo_name` и учитывает реальные значения `O_test`, `C_test`, `E_test`, `A_test`, `N_test`.

Если же CSV с результатами теста отсутствует, сайт показывает только анализ RGB-признаков изображений.

## Экспериментальный анализ на сайте

Для ZIP-набора сайт строит анализ в браузере.

Если в архиве нет результатов тестирования, отображаются только блоки по признакам `X`:

- describe-таблица по RGB-признакам;
- частоты `dominant_channel`;
- гистограммы RGB-признаков;
- boxplot RGB-признаков;
- корреляции `X на X`.

Если в архиве есть CSV с тестовыми значениями, дополнительно строятся:

- describe-таблица по реальным значениям `y`;
- гистограммы шкал OCEAN;
- boxplot шкал OCEAN;
- describe абсолютных ошибок;
- гистограммы абсолютных ошибок;
- boxplot абсолютных ошибок;
- Pearson `X на y`;
- Spearman `X на y`;
- Pearson `y на y`;
- Spearman `y на y`;
- Pearson `model на y`;
- Spearman `model на y`;
- scatter plots `X → y`;
- MAE / RMSE / R² / Pearson / Spearman для текущей RGB-модели;
- базовая 5-fold cross validation для линейной регрессии по RGB-признакам.

## API

### Проверка состояния

```http
GET /api/health
```

Ответ:

```json
{
  "status": "ok"
}
```

### Анализ одного изображения

```http
POST /api/analyze
```

Параметр формы:

```text
file=<image>
```

Ответ содержит:

- `summary`;
- `rgb_statistics`;
- `personality_scores`;
- `personality_explanations`;
- `important_note`.

### Анализ ZIP-архива

```http
POST /api/analyze-zip
```

Параметр формы:

```text
file=<zip>
```

Ответ — CSV-файл `personality_scores.csv`.

## Поддерживаемые форматы

Изображения:

```text
.jpg
.jpeg
.png
.webp
.bmp
.gif
```

Архивы:

```text
.zip
```

CSV с тестовыми значениями:

```text
.csv
```

## Установка

Рекомендуется использовать виртуальное окружение.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск

Из корневой папки проекта:

```bash
cd .\backend\
python -m uvicorn app:app --reload
```

После запуска откройте в браузере:

```text
http://127.0.0.1:8000
```

## Структура проекта

```text
rgb_personality_mvp/
  backend/
    app.py
    analyzer.py
  frontend/
    index.html
    styles.css
    app.js
  requirements.txt
  README.md
```
