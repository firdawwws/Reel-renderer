#!/usr/bin/env python3
"""Turn an editor project (cuts, spelling fixes, hook, captions) + data/<id>.words.json into jobs/<id>.json (render)."""
import json, sys
proj_path, job_id = sys.argv[1], sys.argv[2]
p = json.load(open(proj_path))
words = json.load(open(f'data/{job_id}.words.json'))
for w in words:
    w.pop('cut', None)
for a, b in p.get('cuts', []):
    for i in range(a, min(b, len(words) - 1) + 1):
        words[i]['cut'] = True
for i, t in (p.get('fix') or {}).items():
    if int(i) < len(words):
        words[int(i)]['t'] = t
job = {'step': 'render', 'drive_id': p['drive_id'], 'words': words, 'hook': p.get('hook', {}), 'cap': p.get('cap', {}),
       'items': p.get('items', []), 'gap': p.get('gap', 0.2), 'pad_in': p.get('pad_in', 0.06), 'pad_out': p.get('pad_out', 0.12)}
json.dump(job, open(f'jobs/{job_id}.json', 'w'))
print('kept words:', sum(1 for w in words if not w.get('cut')), '/', len(words))
