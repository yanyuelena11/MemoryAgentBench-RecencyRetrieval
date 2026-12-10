"""Recompute every archived answer's metrics with the pinned upstream evaluator."""
import json
import math
import re
import sys
from zipfile import ZipFile
from analyze import ROOT, ARCHIVES, METRICS, require


def main():
    sys.path.insert(0, str(ROOT))
    from vendor.memoryagentbench.eval_other_utils import default_post_process
    checked = 0
    for path in sorted(ARCHIVES.iterdir()):
        rows = []
        if path.suffix == '.json':
            rows = json.loads(path.read_text())['data']
        elif path.suffix == '.zip':
            with ZipFile(path) as z:
                for name in z.namelist():
                    if not re.match(r'\d{3}-.+\.json$', name) or 'evidence' in name or 'frozen' in name:
                        continue
                    p = json.loads(z.read(name))
                    if 'result' in p:
                        rows.append(p['result'])
                    elif name.endswith('-answers.json'):
                        rows.extend(v['result'] for v in p.values())
        for r in rows:
            metrics, _ = default_post_process({'output': r['output']}, r['answer'])
            for m in METRICS:
                require(math.isclose(metrics[m], r[m], abs_tol=1e-9), f'{path.name}: {r["qa_pair_id"]}: {m} differs')
            checked += 1
    print(f'Upstream evaluator reproduced all four metrics for {checked} archived answer records.')


if __name__ == '__main__':
    main()
