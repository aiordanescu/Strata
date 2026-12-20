"""Print matched groups, including small samples and variation."""
from collections import defaultdict
from pathlib import Path
import json
from statistics import median

groups = defaultdict(list)
for line in Path(__file__).with_name('requests.jsonl').read_text().splitlines():
    row = json.loads(line)
    if row['ok']:
        groups[row['profile'], row['case'], row['temp']].append(row)
    else:
        print('FAILED', row['profile'], row['case'])


def stats(group, k):
    values = [r[k] for r in group]
    return f'{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]'


for key, group in groups.items():
    print(*key, len(group), *(stats(group, k) for k in ('predicted_per_second', 'first_delta', 'wall')),
          'distinct replies', len({r['digest'] for r in group}))
