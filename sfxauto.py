"""Automatic sound design: find moments, pull free sounds from Openverse, listen with earshot, keep only the best.

job["sfx_auto"] = {
  "moments": "auto" | [{"s": src_sec | "t": out_sec | "w": word_idx, "q": "soft pop", "label": "tier pop", "off": -0.02}],
  "n": 3,               # Openverse candidates per moment
  "max_dur": 2.0,       # seconds; longer sounds are skipped
  "len": 0.9,           # cut each placed sound to this many seconds (fade out)
  "vol": -20,           # target peak dBFS of each effect (his voice peaks around -3..-6)
  "min_z": 2.5,         # earshot match z needed ("plausible"); below it a sound is made instead
  "licenses": "cc0,by", # commercial-safe only (no NC / ND)
  "pops": ["soft pop", "bubble pop", "pop click", "wooden pop"],  # auto: queries rotated so pops vary
  "hook_whoosh": false  # auto: add a short whoosh as the hook appears
}
Returns entries for fx.prep_sfx ({"path", "t", "vol", "len", "name"}) plus a report.
"""
import os, json, subprocess, re
import numpy as np
import requests

WORK = os.environ.get('WORK', '/tmp/reel')
API = 'https://api.openverse.org/v1/audio/'
UA = {'User-Agent': 'reel-renderer/1.0 (sound design bot)'}


def auto_moments(job, cfg):
    ms, pops = [], cfg.get('pops') or ['soft pop', 'bubble pop', 'pop click', 'wooden pop']
    if cfg.get('hook_whoosh') and (job.get('hook') or {}).get('text'):
        ms.append({'t': 0.05, 'q': 'whoosh short', 'label': 'hook appears'})
    k = 0
    for it in job.get('items') or []:
        if it.get('anim') == 'pop':
            ms.append({'s': float(it['s']), 'q': pops[k % len(pops)], 'label': f"{it.get('id', 'item')} pops in", 'off': -0.01})
            k += 1
    return ms


def _decode(src, dst, max_len):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True, timeout=60)
    if r.returncode or not r.stdout:
        return None
    a = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2).copy()
    lvl = np.abs(a).max(axis=1)
    pk = float(lvl.max()) if len(lvl) else 0.0
    if pk < 1e-3:
        return None
    clipped = int((lvl >= 0.999).sum())
    st = int(np.argmax(lvl > pk * 0.05))
    a = a[max(0, st - 48):]
    # silent tail: time after the last sample above -40 dB of peak
    lv = np.abs(a).max(axis=1)
    last = int(np.nonzero(lv > pk * 0.01)[0][-1]) if (lv > pk * 0.01).any() else 0
    tail = (len(a) - last) / 48000
    orig = round(last / 48000, 2)  # sounding length after the lead-in trim
    n = int(max_len * 48000)
    a = a[:n]
    f = min(len(a), 2400); a[-f:] *= np.linspace(1, 0, f)[:, None]
    a /= max(np.abs(a).max(), 1e-6)
    a *= 10 ** (-1 / 20)
    import wave
    with wave.open(dst, 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(48000)
        wf.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
    return {'clipped_samples': clipped, 'silent_tail_s': round(tail, 2), 'dur': round(len(a) / 48000, 2), 'orig_dur': orig}


_TOKEN = {}


def _headers(log=None):
    """Openverse refuses anonymous requests from cloud servers: use the registered key (GitHub secrets)"""
    cid, sec = os.environ.get('OPENVERSE_CLIENT_ID'), os.environ.get('OPENVERSE_CLIENT_SECRET')
    if cid and sec and 'tok' not in _TOKEN:
        r = requests.post('https://api.openverse.org/v1/auth_tokens/token/', data={'grant_type': 'client_credentials', 'client_id': cid, 'client_secret': sec}, timeout=30)
        _TOKEN['tok'] = r.json().get('access_token') if r.ok else None
        if log is not None:
            log.append(f'openverse token: HTTP {r.status_code}' + ('' if r.ok else f' {r.text[:120]}'))
    return dict(UA, Authorization='Bearer ' + _TOKEN['tok']) if _TOKEN.get('tok') else UA


def search(q, cfg, used, log=None):
    p = {'q': q, 'license': cfg.get('licenses', 'cc0,by'), 'page_size': 40, 'mature': 'false'}
    r = requests.get(API, params=p, headers=_headers(log), timeout=30)
    res = r.json().get('results', []) if r.ok else []
    if log is not None:
        log.append(f"openverse '{q}': HTTP {r.status_code}, {len(res)} results")
    md = float(cfg.get('max_dur', 2.0)) * 1000
    out, seen = [], set()
    for x in res:
        if x['id'] in used or x['id'] in seen:
            continue
        d = x.get('duration')  # often missing (Freesound): checked after download instead
        if d is not None and (d > md or d < 40):
            continue
        seen.add(x['id']); out.append(x)
    return out


def choose(moment, cfg, d, used, log):
    from earshot import api
    q, n = moment['q'], int(cfg.get('n', 3))
    cands = []
    for x in search(q, cfg, used, log):
        if len(cands) >= n:
            break
        ext = (x.get('filetype') or 'mp3').split('/')[-1]
        raw = os.path.join(d, f"ov_{x['id']}.{ext}")
        try:
            r = requests.get(x['url'], headers=UA, timeout=30)
            if not r.ok or len(r.content) < 500:
                continue
            open(raw, 'wb').write(r.content)
        except Exception as e:
            log.append(f"download failed {x.get('title')}: {e}"); continue
        wav = os.path.join(d, f"ov_{x['id']}.wav")
        qa = _decode(raw, wav, float(cfg.get('len', 0.9)))
        if not qa:
            continue
        if qa['orig_dur'] > float(cfg.get('max_dur', 2.0)):
            continue
        if qa['clipped_samples'] > 20:
            log.append(f"rejected (clipping) {x.get('title')}"); continue
        lic = f"CC {x.get('license', '').upper()} {x.get('license_version') or ''}".strip().replace('CC CC0', 'CC0')
        cands.append({'path': wav, 'source': 'Openverse', 'id': x['id'], 'title': x.get('title'), 'creator': x.get('creator'),
                      'license': lic, 'page': x.get('foreign_landing_url'), 'provider': x.get('provider'), 'qa': qa})
    ranked = {}
    if cands:
        rr = api.rank([c['path'] for c in cands], q)
        ranked = {os.path.basename(r['path']): r for r in rr['results']}
        for c in cands:
            r = ranked.get(os.path.basename(c['path']), {})
            c['z'], c['verdict'], c['sounds_like'] = r.get('z', -9), r.get('verdict', 'no match'), r.get('sounds_most_like')
    cands.sort(key=lambda c: -c['z'])
    best = cands[0] if cands else None
    made = None
    if best is None or best['z'] < float(cfg.get('min_z', 2.5)):
        mp = os.path.join(d, f"made_{re.sub(r'[^a-z0-9]+', '_', q.lower())}_{len(used)}.wav")
        try:
            api.make(q, mp, seed=len(used))
            mw = mp.replace('.wav', '_t.wav')
            qa = _decode(mp, mw, float(cfg.get('len', 0.9)))
            if qa:
                m = api.match(mw, q)
                made = {'path': mw, 'source': 'earshot (made)', 'id': os.path.basename(mp), 'title': f'made: {q}', 'creator': 'earshot make',
                        'license': 'free (generated)', 'page': None, 'qa': qa, 'z': m.get('z', 0), 'verdict': m.get('verdict')}
        except Exception as e:
            log.append(f"make failed for '{q}': {e}")
        if made and (best is None or made['z'] >= best['z'] or best['z'] < 2.0):
            best = made
    return best, cands + ([made] if made else [])


def plan(job, words, segs, src_to_out, out_dur, outdir):
    cfg = job.get('sfx_auto') or {}
    ms = auto_moments(job, cfg) if cfg.get('moments', 'auto') == 'auto' else list(cfg['moments'])
    d = os.path.join(WORK, 'sfxauto'); os.makedirs(d, exist_ok=True)
    keep = os.path.join(outdir, 'sfx'); os.makedirs(keep, exist_ok=True)
    for m in ms:
        if m.get('t') is not None:
            m['_t'] = float(m['t'])
        elif m.get('w') is not None:
            m['_t'] = src_to_out(float(words[int(m['w'])]['s']), segs)
        else:
            m['_t'] = src_to_out(float(m['s']), segs)
        m['_t'] = max(0.0, m['_t'] + float(m.get('off', 0)))
    ms.sort(key=lambda m: m['_t'])
    used, placed, skipped, log = set(), [], [], []
    for m in ms:
        if m['_t'] >= out_dur - 0.05:
            skipped.append({'t': round(m['_t'], 2), 'label': m.get('label'), 'why': 'after the end of the edit'}); continue
        best, cands = choose(m, cfg, d, used, log)
        info = {'t': round(m['_t'], 2), 'label': m.get('label'), 'query': m['q'],
                'candidates': [{'title': c['title'], 'source': c['source'], 'z': c.get('z'), 'verdict': c.get('verdict')} for c in cands]}
        if best is None or best.get('z', -9) < 2.0:
            skipped.append(dict(info, why='no candidate (searched or made) matched well enough')); continue
        used.add(best['id'])
        # two moments under 0.5 s apart: keep the stronger match
        if placed and m['_t'] - placed[-1]['t'] < 0.5:
            if best['z'] <= placed[-1]['z']:
                skipped.append(dict(info, why='under 0.5 s after a stronger sound')); continue
            skipped.append({'t': placed[-1]['t'], 'label': placed[-1]['label'], 'why': 'replaced by a stronger sound under 0.5 s later'})
            placed.pop()
        name = f"{len(placed):02d}_{re.sub(r'[^a-z0-9]+', '_', m['q'].lower())}.wav"
        import shutil; shutil.copy(best['path'], os.path.join(keep, name))
        placed.append(dict(info, t=round(m['_t'], 3), file=f'sfx/{name}', path=best['path'], source=best['source'], title=best['title'],
                           creator=best['creator'], license=best['license'], page=best.get('page'), z=best.get('z'),
                           verdict=best.get('verdict'), qa=best['qa'], vol=float(m.get('vol', cfg.get('vol', -20)))))
    entries = [{'path': p['path'], 't': p['t'], 'vol': p['vol'], 'len': cfg.get('len', 0.9), 'name': p['label']} for p in placed]
    rep = {'placed': [{k: v for k, v in p.items() if k != 'path'} for p in placed], 'skipped': skipped, 'log': log}
    return entries, rep


def check_mix(final, placed, win=0.35):
    """after render: level of the mix where each sound sits vs. the voice just before it (step 5)"""
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', final, '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True)
    a = np.frombuffer(r.stdout, dtype=np.float32)
    db = lambda x: round(20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))) if len(x) else 0, 1e-6)), 1)
    out = []
    for p in placed:
        i = int(p['t'] * 16000)
        at, before = a[i:i + int(win * 16000)], a[max(0, i - 32000):i]
        out.append({'t': p['t'], 'label': p['label'], 'mix_rms_db': db(at), 'voice_rms_db_before': db(before),
                    'mix_peak_db': round(20 * np.log10(max(float(np.abs(at).max()) if len(at) else 0, 1e-6)), 1)})
    return out
