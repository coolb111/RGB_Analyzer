"""Render the automatic OCEAN comparison using the supplied workbook layout."""
from collections import Counter
from io import BytesIO
from math import isfinite
from textwrap import shorten, wrap

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .dataset import TRAITS


SPLITS = (('test', 'Test', 23.4), ('validation', 'Validation', 18.75), ('train', 'Train', 18.75))
METRICS = (
    ('mae', 'MAE', 1, '0.000', 'MIN', (16.5546875, 5.5546875, 5.5546875, 7.21875, 5.5546875, 6.5546875)),
    ('rmse', 'RMSE', 8, '0.000', 'MIN', (23.33203125, 6.5546875, 6.5546875, 9, 6.5546875, 6.5546875)),
    ('r2', 'R²', 15, '0.0%', 'MAX', (23.33203125, 7.109375, 7.109375, 7.109375, 7.109375, 7.109375)),
)
TABULAR_LABELS = {'heuristic': 'Эвристика', 'color_parameterization': 'Математика'}


def _name(row):
    model = row['name']
    category = TABULAR_LABELS.get(row.get('family'))
    representation = row.get('method_label', '') if category else ''
    depth = row.get('depth_label')
    if depth:
        if representation:
            representation += f' ({depth})'
        else:
            model += f' ({depth})'
    return ' · '.join(part for part in (category, representation, model) if part)


def _text(sheet, row, column, value, font, alignment):
    cell = sheet.cell(row, column, ILLEGAL_CHARACTERS_RE.sub('', value))
    cell.data_type = 's'
    cell.font = font
    cell.alignment = alignment
    return cell


def ocean_xlsx(experiments):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Лист1'
    sheet.sheet_format.defaultRowHeight = 14.4
    body_font = Font(name='Aptos Narrow', size=11, color='FF000000')
    header_font = Font(name='Aptos Narrow', size=11, bold=True, color='FF000000')
    title_font = Font(name='Aptos Narrow', size=18, bold=True, color='FF000000')
    middle = Alignment(vertical='center')
    header = Alignment(horizontal='center', vertical='center', wrap_text=True)
    body = Alignment(vertical='center', wrap_text=True)
    green = PatternFill(patternType='solid', fgColor='FF92D050')
    yellow = PatternFill(patternType='solid', fgColor='FFFFFF00', bgColor='FFFFFF00')

    labels = [_name(row) for row in experiments]
    frequencies = Counter(labels)
    labels = [f"{label} · №{row['id']}" if frequencies[label] > 1 else label
              for label, row in zip(labels, experiments, strict=True)]
    desired_width = min(84, max(map(len, labels), default=0) + 5)
    for _, _, start, _, _, widths in METRICS:
        for column, width in enumerate(widths, start):
            sheet.column_dimensions[get_column_letter(column)].width = max(width, desired_width) if column == start else width

    for index, (split, title, height) in enumerate(SPLITS):
        heading = 1 + index * (len(experiments) + 5)
        first, last = heading + 3, heading + 2 + len(experiments)
        _text(sheet, heading, 1, title, title_font, middle)
        sheet.row_dimensions[heading].height = height
        for offset, label in enumerate(labels):
            lines = len(wrap(label, width=max(12, desired_width-5)))
            if lines > 1:
                sheet.row_dimensions[first + offset].height = 14.4 * lines
        split_metrics = [{value['trait']: value for value in (row.get('metrics', {}).get(split) or ())}
                         for row in experiments]
        for key, name, start, number_format, extremum, _ in METRICS:
            _text(sheet, heading, start + 3, name, title_font, middle)
            for column, value in enumerate(('Модель', *TRAITS), start):
                _text(sheet, heading + 2, column, value, header_font, header)
            for offset, (label, row, scores) in enumerate(zip(labels, experiments, split_metrics, strict=True)):
                line = first + offset
                cell = _text(sheet, line, start, label, body_font, body)
                if row.get('family') in TABULAR_LABELS:
                    cell.fill = green
                for column, trait in enumerate(TRAITS, start + 1):
                    value = scores.get(trait, {}).get(key)
                    cell = sheet.cell(line, column)
                    if type(value) in (int, float) and isfinite(value):
                        cell.value = value
                    cell.font = body_font
                    cell.alignment = body
                    cell.number_format = number_format
            if first <= last:
                col, end = get_column_letter(start + 1), get_column_letter(start + len(TRAITS))
                source = f'{col}{first}'
                rule = FormulaRule(
                    formula=[f'AND(COUNT({source})=1,{source}={extremum}({col}${first}:{col}${last}))'],
                    font=Font(bold=True), fill=yellow,
                )
                sheet.conditional_formatting.add(f'{source}:{end}{last}', rule)

    notes = [f"{label} — {stage}: {row[key]}" for label, row in zip(labels, experiments, strict=True)
             for stage, key in (('обучение', 'error'), ('Test', 'test_error')) if row.get(key)]
    for line, note in enumerate(notes, last + 2):
        sheet.merge_cells(start_row=line, start_column=1, end_row=line, end_column=20)
        _text(sheet, line, 1, shorten(note, width=540, placeholder='…'), body_font, body)
        sheet.row_dimensions[line].height = max(24, 14.4 * len(wrap(note[:540], width=125)))
    stream = BytesIO()
    workbook.save(stream)
    return stream.getvalue()
