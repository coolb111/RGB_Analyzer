"""Build an auditable RGB dataset from an archive, without extracting files."""
import csv
import io
import logging
import math
from collections import Counter
from contextlib import contextmanager
from pathlib import PurePosixPath
import zipfile

import numpy as np
import pandas as pd

from PIL import Image

from .features import FeatureCache
from .rgb_features import RGB_FEATURE_COLUMNS, pixel_digest, prepare_rgb

TRAITS = ('O', 'C', 'E', 'A', 'N')
TARGETS = [f'{trait}_test' for trait in TRAITS]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
FEATURE_COLUMNS = list(RGB_FEATURE_COLUMNS)
TIME_COLUMN = 'diff_date'
logger = logging.getLogger(__name__)


def photo_key(value):
    value = str(value or '').strip().replace('\\', '/')
    return PurePosixPath(value).stem.casefold() if value else ''


def parse_diff_date(value):
    text = '' if value is None else str(value).strip()
    if not text:
        raise ValueError('Укажите diff_date в секундах.')
    try:
        seconds = float(text.replace(',', '.'))
    except ValueError:
        raise ValueError('diff_date должно быть неотрицательным конечным числом секунд.') from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('diff_date должно быть неотрицательным конечным числом секунд.')
    return seconds


def order_history(photos):
    '''Order (index, photo_name, diff_date) and return adjacent and absolute differences in seconds.'''
    ordered = sorted(photos, key=lambda photo: (-photo[2], photo[1]))
    indices, _, seconds = zip(*ordered)
    gaps = [0., *(abs(right - left) for left, right in zip(seconds, seconds[1:]))]
    return list(indices), gaps, list(seconds)


def group_participants(rows, *, timed_only):
    """Use the same participant and photo membership for every approach."""
    groups = {}
    for index, row in enumerate(rows):
        key = row.get('participant_id') or row['photo_name']
        groups.setdefault(key, []).append((index, row))
    participants, counts, issues = [], [], []
    for key, photos in groups.items():
        targets = {tuple(row[column] for column in TARGETS) for _, row in photos}
        timed = [(index, row['photo_name'], row[TIME_COLUMN])
                 for index, row in photos if TIME_COLUMN in row]
        conflict = len(targets) != 1
        eligible = not conflict and (not timed_only or bool(timed))
        counts.append({'participant_id': key, 'photos': len(photos), 'timed': len(timed),
                       'eligible': eligible, 'conflicting_scores': conflict})
        if conflict:
            issues.append({'item': key, 'reason': 'Разные оценки OCEAN. Участник исключён из обучения.'})
        if eligible:
            if timed_only:
                indices, gaps, seconds = order_history(timed)
            else:
                indices = [index for index, _ in photos]
                gaps, seconds = [], []
            participants.append({'indices': indices, 'gap_seconds': gaps, 'absolute_seconds': seconds, 'target': next(iter(targets))})
    return participants, counts, issues


PARTICIPANT_STATISTICS = ('std', 'min', 'max')


def aggregate_features(frame, participants, features, statistics=()):
    """One vector per participant. The modal category has a deterministic tie break."""
    numeric = [name for name in features if name != 'dominant_channel']
    columns = [*features, *(f'{name}_{stat}' for stat in statistics for name in numeric)]
    if not participants:
        return pd.DataFrame(columns=columns)
    groups = np.repeat(np.arange(len(participants)), [len(user['indices']) for user in participants])
    positions = [index for user in participants for index in user['indices']]
    grouped = frame.iloc[positions].groupby(groups, sort=False)
    aggregate = grouped[numeric].mean()
    for stat in statistics:
        values = grouped[numeric].std(ddof=0) if stat == 'std' else grouped[numeric].agg(stat)
        aggregate = aggregate.join(values.add_suffix(f'_{stat}'))
    if 'dominant_channel' in features:
        def category(values):
            modes = values.dropna().mode()
            return modes.iat[0] if len(modes) else ''
        aggregate['dominant_channel'] = grouped['dominant_channel'].agg(category)
    return aggregate[columns]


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
    has_diff_date = TIME_COLUMN in headers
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
        if has_diff_date:
            try:
                parsed[TIME_COLUMN] = parse_diff_date(row[TIME_COLUMN])
            except ValueError as error:
                issues.append({'item': key or f'Строка {index}', 'reason': str(error)})
        if not parsed['valid']:
            issues.append({'item': key or f'Строка {index}', 'reason': 'Пустой идентификатор, группа или некорректные оценки 0–100'})
        records.append(parsed)
    counts = Counter(r['key'] for r in records if r['key'])
    duplicates = {k for k, count in counts.items() if count > 1}
    for key in sorted(duplicates):
        issues.append({'item': key, 'reason': 'Повтор идентификатора в CSV: все строки с этим ключом исключены'})
    valid = {r['key']: r for r in records if r['valid'] and r['key'] not in duplicates}
    return valid, grouped, len(records), issues, sum(counts[k] for k in duplicates), has_diff_date


def _archive_files(archive):
    return [entry for entry in archive.infolist()
            if not entry.is_dir() and '__MACOSX' not in entry.filename.split('/')]


def image_entries(archive):
    entries = _archive_files(archive)
    if len(entries) > 10000 or sum(i.file_size for i in entries) > 512 * 1024**2:
        raise ValueError('Архив слишком большой: максимум 10 000 файлов и 512 МБ после распаковки.')
    images = [i for i in entries if PurePosixPath(i.filename).suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise ValueError('В архиве не найдено поддерживаемых изображений.')
    return images


def decode_image(archive, entry):
    if entry.file_size > 30 * 1024**2:
        raise ValueError('Изображение больше 30 МБ')
    with Image.open(io.BytesIO(archive.read(entry))) as opened:
        return prepare_rgb(opened)


def build_dataset(content, progress=lambda *args: None, *, cache=None, identities=None, stats=None):
    cache = cache if cache is not None else FeatureCache()
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as error:
        raise ValueError('Файл не является корректным ZIP-архивом.') from error
    with archive:
        entries = _archive_files(archive)
        images = image_entries(archive)
        csv_files = [i for i in entries if i.filename.lower().endswith('.csv')]
        issues, scores, grouped, csv_rows, duplicate_scores = [], {}, False, 0, 0
        csv_error, has_diff_date = None, False
        if len(csv_files) == 1:
            try:
                scores, grouped, csv_rows, score_issues, duplicate_scores, has_diff_date = read_scores(archive.read(csv_files[0]))
                issues.extend(score_issues)
            except (ValueError, zipfile.BadZipFile, RuntimeError) as error:
                logger.warning('Could not read ZIP score table', exc_info=True)
                csv_error = str(error)
        elif len(csv_files) > 1:
            csv_error = 'В архиве несколько CSV. Оставьте одну таблицу с результатами опросника.'
        else:
            csv_error = 'В архиве нет CSV с оценками. Доступна статистика изображений; для обучения добавьте таблицу опросника.'
        counts = Counter(photo_key(i.filename) for i in images)
        rows, hashes, matched = [], set(), set()
        invalid_images = duplicate_images = duplicate_content = 0
        for index, entry in enumerate(images):
            key = photo_key(entry.filename)
            if counts[key] > 1:
                duplicate_images += 1
                issues.append({'item': entry.filename, 'reason': 'Неоднозначный ключ изображения: повтор имени без расширения'})
                continue
            try:
                original = decode_image(archive, entry)
                digest = pixel_digest(original).hexdigest()
            except (OSError, ValueError, Image.DecompressionBombError, zipfile.BadZipFile, RuntimeError):
                logger.warning('Could not decode ZIP image %d', index + 1, exc_info=True)
                invalid_images += 1
                issues.append({'item': entry.filename, 'reason': 'Изображение не удалось прочитать или оно слишком большое'})
                continue
            if digest in hashes:
                duplicate_content += 1
                issues.append({'item': entry.filename, 'reason': 'Повтор пикселей другого изображения'})
                continue
            def status(stage):
                progress(5 + int(20 * index / len(images)), f'{stage} · {index + 1}/{len(images)}')

            features = cache.base(original, digest, notify=status, stats=stats)
            if identities is not None:
                identities[key] = digest
            hashes.add(digest)
            row = {'photo_name': key, **features}
            if key in scores:
                row.update({column: scores[key][column] for column in TARGETS})
                if grouped:
                    row['participant_id'] = scores[key]['participant_id']
                if TIME_COLUMN in scores[key]:
                    row[TIME_COLUMN] = scores[key][TIME_COLUMN]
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
            'csv_error': csv_error, 'has_diff_date': has_diff_date,
            'valid_diff_date': sum(TIME_COLUMN in row for row in rows),
        }
        return {'rows': rows, 'summary': summary, 'issues': issues, 'features': FEATURE_COLUMNS, 'targets': TARGETS}


def export_csv(dataset: dict) -> bytes:
    rows = dataset['rows']
    columns = ['photo_name', *dataset['features'], *TARGETS]
    if any('participant_id' in row for row in rows):
        columns.append('participant_id')
    if dataset['summary'].get('has_diff_date'):
        columns.append(TIME_COLUMN)
    output = io.StringIO()
    output.write('sep=;\n')
    writer = csv.DictWriter(output, fieldnames=columns, delimiter=';', extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode('utf-8-sig')


def matched_rows(dataset: dict) -> list[dict]:
    return [row for row in dataset['rows'] if all(target in row for target in TARGETS)]


@contextmanager
def open_matched_images(content):
    """Decode a validated photo by name only when an input is missing."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entries = {photo_key(entry.filename): entry for entry in image_entries(archive)}
        yield lambda name: decode_image(archive, entries[name])
