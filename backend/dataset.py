"""Build an auditable RGB dataset from an archive, without extracting files."""
import csv
import hashlib
import io
import math
from collections import Counter
from pathlib import PurePosixPath
import zipfile

from PIL import Image, ImageOps, UnidentifiedImageError

if __package__:
    from .rgb_features import extract_rgb_features
else:
    from rgb_features import extract_rgb_features

TRAITS = ('O', 'C', 'E', 'A', 'N')
TARGETS = [f'{trait}_test' for trait in TRAITS]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
# Explicit versioned schema shared by training and inference; never infer X from CSV.
FEATURE_COLUMNS = [
    'mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b', 'brightness',
    'contrast', 'saturation', 'bright_pixel_ratio', 'dark_pixel_ratio',
    'mid_pixel_ratio', 'warm_ratio', 'cool_ratio', 'green_ratio', 'vivid_ratio',
    'muted_ratio', 'color_balance', 'colorfulness', 'palette_entropy',
    'dominant_color_share', 'coarse_unique_ratio', 'dynamic_range',
    'extreme_range', 'edge_density', 'q05_brightness', 'q10_brightness',
    'q25_brightness', 'q50_brightness', 'q75_brightness', 'q90_brightness',
    'q95_brightness', 'shadow_pressure', 'highlight_pressure', 'dominant_channel',
]
NUMERIC_COLUMNS = FEATURE_COLUMNS[:-1]
FEATURE_VERSION = 'rgb-35-v1'


def photo_key(value):
    value = str(value or '').strip().replace('\\', '/')
    return PurePosixPath(value).stem.casefold() if value else ''


def read_scores(content):
    try:
        source = content.decode('utf-8-sig')
    except UnicodeDecodeError:
        source = content.decode('cp1251')
    source = source.lstrip('\r\n')
    first, _, rest = source.partition('\n')
    if first.lower().startswith('sep='):
        delimiter, source = first[4:].strip('\r'), rest
    else:
        delimiter = max((',', ';', '\t'), key=first.count)
    if delimiter not in (',', ';', '\t'):
        raise ValueError('Неизвестный разделитель CSV.')
    reader = csv.reader(io.StringIO(source), delimiter=delimiter)
    headers = [x.strip() for x in next(reader, [])]
    if len(headers) != len(set(headers)):
        raise ValueError('В CSV повторяются названия столбцов.')
    key_column = next((c for c in ['photo_name', 'id', 'filename', 'file_name'] if c in headers), None)
    if key_column is None or any(c not in headers for c in TARGETS):
        raise ValueError('В CSV нужны photo_name (или id) и O_test, C_test, E_test, A_test, N_test.')
    records, issues = [], []
    grouped = 'participant_id' in headers
    for index, cells in enumerate(reader, 2):
        if not cells or not any(x.strip() for x in cells):
            continue
        if len(cells) != len(headers):
            records.append({'key': '', 'valid': False})
            issues.append({'item': f'Строка {index}', 'reason': 'Число полей не совпадает с заголовком'})
            continue
        row = dict(zip(headers, cells))
        key = photo_key(row[key_column])
        parsed = {'key': key, 'valid': bool(key)}
        for column in TARGETS:
            try:
                number = float(row[column].strip().removesuffix('%').strip().replace(',', '.'))
                if not math.isfinite(number) or not 0 <= number <= 100:
                    raise ValueError()
                parsed[column] = number
            except ValueError:
                parsed['valid'] = False
        if grouped:
            parsed['participant_id'] = row['participant_id'].strip()
            if not parsed['participant_id']:
                parsed['valid'] = False
        if not parsed['valid']:
            issues.append({'item': key or f'Строка {index}', 'reason': 'Пустой идентификатор, группа или некорректные оценки 0–100'})
        records.append(parsed)
    counts = Counter(r['key'] for r in records if r['key'])
    duplicates = {k for k, count in counts.items() if count > 1}
    for key in sorted(duplicates):
        issues.append({'item': key, 'reason': 'Повтор идентификатора в CSV: все строки с этим ключом исключены'})
    valid = {r['key']: r for r in records if r['valid'] and r['key'] not in duplicates}
    return valid, grouped, len(records), issues, sum(counts[k] for k in duplicates)


def build_dataset(content, progress=lambda *args: None):
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as error:
        raise ValueError('Файл не является корректным ZIP-архивом.') from error
    with archive:
        entries = [i for i in archive.infolist() if not i.is_dir() and '__MACOSX' not in i.filename.split('/')]
        if len(entries) > 10000 or sum(i.file_size for i in entries) > 512 * 1024**2:
            raise ValueError('Архив слишком большой: максимум 10 000 файлов и 512 МБ после распаковки.')
        images = [i for i in entries if PurePosixPath(i.filename).suffix.lower() in IMAGE_EXTENSIONS]
        csv_files = [i for i in entries if i.filename.lower().endswith('.csv')]
        if not images:
            raise ValueError('В архиве не найдено поддерживаемых изображений.')
        issues, scores, grouped, csv_rows, duplicate_scores = [], {}, False, 0, 0
        csv_error = None
        if len(csv_files) == 1:
            try:
                scores, grouped, csv_rows, score_issues, duplicate_scores = read_scores(archive.read(csv_files[0]))
                issues.extend(score_issues)
            except (ValueError, zipfile.BadZipFile, RuntimeError) as error:
                csv_error = str(error)
        elif len(csv_files) > 1:
            csv_error = 'В архиве несколько CSV. Оставьте одну таблицу с результатами опросника.'
        else:
            csv_error = 'В архиве нет CSV с оценками. Доступна статистика изображений; для обучения добавьте таблицу опросника.'
        counts = Counter(photo_key(i.filename) for i in images)
        rows, hashes, matched = [], set(), set()
        invalid_images = duplicate_images = duplicate_content = 0
        for index, entry in enumerate(images):
            progress(5 + int(20 * index / len(images)), f'Извлечение RGB: {index + 1} из {len(images)}')
            key = photo_key(entry.filename)
            if counts[key] > 1:
                duplicate_images += 1
                issues.append({'item': entry.filename, 'reason': 'Неоднозначный ключ изображения: повтор имени без расширения'})
                continue
            try:
                if entry.file_size > 30 * 1024**2:
                    raise ValueError('Изображение больше 30 МБ')
                with Image.open(io.BytesIO(archive.read(entry))) as image:
                    image = ImageOps.exif_transpose(image).convert('RGB')
                    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    if digest in hashes:
                        duplicate_content += 1
                        issues.append({'item': entry.filename, 'reason': 'Повтор пикселей другого изображения'})
                        continue
                    features = extract_rgb_features(image)
                hashes.add(digest)
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError, zipfile.BadZipFile, RuntimeError):
                invalid_images += 1
                issues.append({'item': entry.filename, 'reason': 'Изображение не удалось прочитать или оно слишком большое'})
                continue
            row = {'photo_name': key, **features}
            if key in scores:
                row.update({column: scores[key][column] for column in TARGETS})
                if grouped:
                    row['participant_id'] = scores[key]['participant_id']
                matched.add(key)
            else:
                issues.append({'item': entry.filename, 'reason': 'Нет однозначно сопоставленных полных результатов опросника'})
            rows.append(row)
        missing_files = sorted(set(scores) - set(counts))
        issues.extend({'item': key, 'reason': 'Для строки опросника нет изображения'} for key in missing_files)
        summary = {
            'images_total': len(images), 'images_valid': len(rows), 'matched': len(matched),
            'excluded_images': len(images) - len(matched), 'csv_rows': csv_rows,
            'excluded_csv_rows': csv_rows - len(matched), 'invalid_images': invalid_images,
            'duplicate_images': duplicate_images, 'duplicate_content': duplicate_content,
            'duplicate_score_rows': duplicate_scores, 'missing_files': len(missing_files),
            'images_without_scores': len(rows) - len(matched), 'grouped': grouped,
            'csv_error': csv_error,
        }
        return {'rows': rows, 'summary': summary, 'issues': issues, 'features': FEATURE_COLUMNS, 'targets': TARGETS}


def export_csv(rows):
    columns = ['photo_name', *FEATURE_COLUMNS, *TARGETS]
    if any('participant_id' in row for row in rows):
        columns.append('participant_id')
    output = io.StringIO()
    output.write('sep=;\n')
    writer = csv.DictWriter(output, fieldnames=columns, delimiter=';', extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode('utf-8-sig')
