"""Generate Table S9 from the eight reported split results at archival precision."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


SEEDS = (3001425731, 3238713655, 1528540548, 3115393143, 2100732299, 419301441, 1735417254, 117814515)
METRICS = ('auc', 'ap', 'brier')
COLUMNS = tuple(f'{model}_{metric}' for model in ('ridge', 'bayes') for metric in METRICS)
HEADER = ('split', 'seed', 'evaluation_uc_positive', 'evaluation_uc_negative', *COLUMNS)


def archival_rows(paths):
    results = {}
    for path in paths:
        with ZipFile(path) as bundle:
            member = 'evaluation_metrics.csv'
            raw = bundle.read(member)
            manifest = dict(reversed(line.split(maxsplit=1)) for line in
                            bundle.read('SHA256SUMS.txt').decode('utf-8-sig').splitlines() if line.strip())
            if sha256(raw).hexdigest() != manifest[member].lower():
                raise ValueError(f'Metric file checksum mismatch in {path.name}')
            for row in csv.DictReader(StringIO(raw.decode('utf-8-sig'))):
                if not row['split_seed']:
                    continue
                key = (int(row['split_seed']), row['model'].lower())
                if key in results:
                    raise ValueError('A seed/model pair occurs more than once')
                results[key] = row
    for number, seed in enumerate(SEEDS, 1):
        row = dict(split=number, seed=seed, evaluation_uc_positive=40, evaluation_uc_negative=35)
        for model in ('ridge', 'bayes'):
            record = results[seed, model]
            if (int(record['n']), int(record['events'])) != (75, 40):
                raise ValueError(f'Unexpected evaluation class totals for seed {seed}')
            for metric, field in zip(METRICS, ('AUC', 'PR_AUC', 'Brier'), strict=True):
                row[f'{model}_{metric}'] = record[field]
        yield row


def three(value):
    return str(Decimal(value).quantize(Decimal('.001'), rounding=ROUND_HALF_UP))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archives', type=Path, nargs=2, metavar=('FIRST_ZIP', 'SECOND_ZIP'))
    source.add_argument('--aggregate', type=Path, help='Public full-precision aggregate CSV')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.archives:
        rows = list(archival_rows(args.archives))
    else:
        with args.aggregate.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
    if tuple(int(row['seed']) for row in rows) != SEEDS or any(
        (int(row['split']), int(row['evaluation_uc_positive']), int(row['evaluation_uc_negative'])) != (i, 40, 35)
        for i, row in enumerate(rows, 1)
    ):
        raise ValueError('Rows do not match the eight reported seeds and cohort totals')
    numeric = [{key: Decimal(row[key]) for key in COLUMNS} for row in rows]
    if any(not (Decimal(0) <= value <= Decimal(1)) for row in numeric for value in row.values()):
        raise ValueError('One or more Table S9 metrics are outside [0, 1]')
    stats = {}
    for key in COLUMNS:
        values = [row[key] for row in numeric]
        stats[key] = dict(median=three(median(values)), minimum=three(min(values)), maximum=three(max(values)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'table_s9_full_precision.csv', rows)
    rounded = [{**row, **{key: three(row[key]) for key in COLUMNS}} for row in rows]
    write_csv(args.output / 'table_s9.csv', rounded)
    latex = '\n'.join(' & '.join(str(row[key]) for key in HEADER) + r' \\' for row in rounded)
    (args.output / 'table_s9_rows.tex').write_text(latex + '\n', encoding='utf-8')
    (args.output / 'table_s9_summary.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
