#!/usr/bin/env python3
"""Long-form course cutter (horizontal, no captions).

course/<name>.json:
  {"name": "...", "stage": "transcribe" | "render", "folder": "Drive subfolder",
   "parts": [{"drive_id": "..."}, ...], "gap": 0.45, "pad_in": 0.1, "pad_out": 0.2}

stage transcribe (one runner per part): words + Gemini picks the final take of every line
  -> out/<name>/p<k>.words.json, p<k>.cuts.json (word indexes to cut), p<k>.review.txt
stage render (one runner per part): cut with course/<name>/p<k>.cuts.json, upload part to Drive;
  finish: join the parts in order -> one MP4 in Drive, part files trashed.

usage: course.py part <cfg> <k>   |   course.py finish <cfg>
"""
import json, os, re, sys, time, traceback
import render as R

FILLERS = {'um', 'uh', 'erm', 'uhm', 'umm', 'uhh', 'hmm', 'ah', 'er', 'mm'}


# ---------- Drive (token from Firdaws's Apps Script) ----------
def drive_token(folder):
    import requests
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': folder}, data=b'', timeout=120)
    d = json.loads(r.text)
    return d['token'], d['folder']


def drive_put(path, name, folder):
    import requests
    tok, fid = drive_token(folder)
    h = {'Authorization': 'Bearer ' + tok}
    r = requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true',
                      headers={**h, 'Content-Type': 'application/json; charset=UTF-8'}, json={'name': name, 'parents': [fid]}, timeout=120)
    r.raise_for_status()
    loc, size, chunk = r.headers['Location'], os.path.getsize(path), 64 * 1024 * 1024
    with open(path, 'rb') as f:
        pos = 0
        while pos < size:
            data = f.read(chunk)
            end = pos + len(data) - 1
            for attempt in range(5):
                try:
                    r = requests.put(loc, headers={'Content-Range': f'bytes {pos}-{end}/{size}'}, data=data, timeout=600)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5)
            if r.status_code not in (200, 201, 308):
                raise RuntimeError(f'Drive upload failed {r.status_code}: {r.text[:300]}')
            pos = end + 1
    return r.json()['id']


def drive_get(file_id, path):
    import requests
    tok, _ = drive_token('Unsorted')
    with requests.get(f'https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true',
                      headers={'Authorization': 'Bearer ' + tok}, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path, 'wb') as f:
            for b in r.iter_content(8 * 1024 * 1024):
                f.write(b)
    return path


def drive_delete(file_id):
    """Permanent delete (doesn't sit in the trash using storage)."""
    import requests
    tok, _ = drive_token('Unsorted')
    requests.delete(f'https://www.googleapis.com/drive/v3/files/{file_id}', headers={'Authorization': 'Bearer ' + tok}, timeout=60)


def drive_trash(file_id):
    import requests
    tok, _ = drive_token('Unsorted')
    requests.patch(f'https://www.googleapis.com/drive/v3/files/{file_id}', headers={'Authorization': 'Bearer ' + tok}, json={'trashed': True}, timeout=60)


def asset(ref):
    """a file attached to a draft (private) release of this repo: asset:<tag>/<name>"""
    import subprocess
    tag, name = ref[6:].split('/', 1)
    os.makedirs(R.WORK, exist_ok=True)
    path = os.path.join(R.WORK, name)
    if not (os.path.exists(path) and os.path.getsize(path) > 1000):
        subprocess.run(['gh', 'release', 'download', tag, '-R', os.environ['GITHUB_REPOSITORY'], '-p', name, '-D', R.WORK, '--clobber'], check=True)
    return path


def source(drive_id):
    if drive_id.startswith('asset:'):
        return asset(drive_id)
    try:
        return R.get_video(drive_id)
    except Exception:
        return drive_get(drive_id, os.path.join(R.WORK, f'src-{drive_id}'))


# ---------- Gemini: pick the final take of every line ----------
def phrases(words):
    out, cur = [], []
    for i, w in enumerate(words):
        if cur and (w['s'] - words[i - 1]['e'] > 0.35 or len(cur) >= 25):
            out.append(cur); cur = []
        cur.append(i)
        if re.search(r'[.?!]$', w['t']) and len(cur) >= 4:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def gemini_models():
    import requests
    key = os.environ['GEMINI_API_KEY']
    r = requests.get('https://generativelanguage.googleapis.com/v1beta/models', params={'key': key, 'pageSize': 200}, timeout=60)
    found = []
    for m in r.json().get('models', []):
        n = m['name'].split('/')[-1]
        mm = re.fullmatch(r'gemini-(\d+(?:\.\d+)?)-(pro|flash)', n)
        if mm and 'generateContent' in m.get('supportedGenerationMethods', []):
            found.append((float(mm.group(1)), mm.group(2) == 'pro', n))
    found.sort(reverse=True)
    names = [n for _, _, n in found]
    return names or ['gemini-2.5-pro', 'gemini-2.5-flash']


PROMPT = """You are editing the raw recording of one lesson of a course. The speaker films in one long take and often:
- says a line, stops, and says it again (sometimes 3-4 times) until he is happy;
- starts a sentence, trails off, and restarts it;
- makes a mistake and corrects himself;
- says filler, talks to himself or to someone off camera ("cut that", "let me redo that", "one more time").

Below is the transcript split into numbered phrases, with the time in seconds.
Return the ids of the phrases to DROP so that the phrases left, read in order, are one clean, natural lesson where every point is said exactly once.
Rules:
- For a line said more than once, keep only the LAST complete, correct take and drop the earlier ones, unless an earlier take is clearly better and complete (say so in "why").
- Drop false starts, abandoned or broken-off sentences, self-corrections that are replaced, notes to the editor, off-camera chatter, and phrases that are only filler.
- Never drop real content that is said only once. When unsure, keep it.
- Do not rewrite anything; only choose.
Return JSON only: {"drop": [{"id": 12, "why": "retake of 15"}, ...]}

Transcript:
"""


def decide(words):
    import requests
    ph = phrases(words)
    lines = [f'{k}: [{words[p[0]]["s"]:.0f}] ' + ' '.join(words[i]['t'] for i in p) for k, p in enumerate(ph)]
    key, last = os.environ['GEMINI_API_KEY'], None
    for model in gemini_models()[:4]:
        for attempt in range(3):
            try:
                r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=600,
                                  json={'contents': [{'parts': [{'text': PROMPT + '\n'.join(lines)}]}],
                                        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                if r.status_code == 429:
                    time.sleep(30); last = r.text[:200]; continue
                r.raise_for_status()
                txt = r.json()['candidates'][0]['content']['parts'][0]['text']
                drop = json.loads(txt)['drop']
                return model, ph, lines, {int(d['id']): d.get('why', '') for d in drop if 0 <= int(d['id']) < len(ph)}
            except Exception as e:
                last = f'{model}: {e}'
                time.sleep(5)
    raise RuntimeError('Gemini failed: ' + str(last))


# ---------- prep (before cutting) and polish (after) for screen-recorded long-form ----------
def _pcm(path, sr=4000, start=0.0, dur=None):
    import numpy as np, subprocess
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}'] + (['-t', f'{dur:.3f}'] if dur else []) + ['-i', path, '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-']
    r = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32)


def sync_offset(main, phone, at, search=40.0, sr=4000):
    """where the phone recording starts in the main video's time, by matching their sound (None if the phone has no usable sound)"""
    import numpy as np
    p = _pcm(phone, sr, 0, 90)
    if len(p) < sr * 5 or float(np.sqrt(np.mean(p ** 2))) < 1e-3:
        return None, 'phone audio silent'
    lo = max(0.0, at - search)
    m = _pcm(main, sr, lo, 2 * search + 90)
    env = lambda x: np.convolve(np.abs(x), np.ones(sr // 50) / (sr // 50), mode='same')
    a, b = env(m) - env(m).mean(), env(p) - env(p).mean()
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)[:len(a) - len(b) + 1]
    k = int(np.argmax(c))
    score = float(c[k] / (np.linalg.norm(a[k:k + len(b)]) * np.linalg.norm(b) + 1e-9))
    return lo + k / sr, f'score {score:.2f}'


def prep_deskcam(src, cfg, k, st):
    """Screen recording with a baked-in webcam (OBS). In source time, before cutting:
    - board = screen cropped to the content (no browser bars/taskbar), scaled to 1080p, optional eased zooms to a point;
    - webcam cut out of the source and laid back on top, never zoomed (stays still);
    - while a phone recording plays: split screen, big webcam left, phone right."""
    L = cfg['layout']; W, H = 1920, 1080
    bx, by, bw, bh = L['board']            # board crop in source px
    cx, cy, cw, ch = L['cam']              # webcam rect in source px
    sx, sy = W / bw, H / bh
    zooms = L.get('zooms', [])
    if L.get('board_steps'):  # the board crop follows the content: [start s, left edge]; the webcam area is painted out per section
        ex = str(L['board_steps'][-1][1])
        for (t0_, x_), (t1_, _) in reversed(list(zip(L['board_steps'][:-1], L['board_steps'][1:]))):
            ex = f"if(lt(t,{t1_}),{x_},{ex})"
        paint = ''.join(f"drawbox=x=0:y={cy - 2}:w={w_}:h=ih:color={col}:t=fill:enable='gte(t,{a})*lt(t,{b})'," for a, b, col, w_ in L['fills'])
        # private details (links, emails) painted out in the source picture: [from s, to s, x, y, w, h, colour]
        paint += ''.join(f"drawbox=x={x_}:y={y_}:w={w_}:h={h_}:color={col}:t=fill:enable='gte(t,{a})*lt(t,{b})'," for a, b, x_, y_, w_, h_, col in L.get('hides', []))
        shp = f",unsharp=5:5:{L['sharpen']}" if L.get('sharpen') else ''
        fc = ["[0:v]fps=30,split=4[s1][s2][s3][s4]", f"[s1]{paint}crop={bw}:{bh}:'{ex}':{by},scale={W}:{H}:flags=lanczos{shp},setsar=1[b0]"]
    else:
        fc = [f"[0:v]fps=30,split=4[s1][s2][s3][s4]",
              f"[s1]crop={bw}:{bh}:{bx}:{by},scale={W}:{H}:flags=lanczos,setsar=1,"
              f"drawbox=x=0:y={int((cy - by) * sy) - 12}:w={int((cx + cw - bx) * sx) + 12}:h={H}:color={L.get('fill', '0xEEEEEB')}:t=fill[b0]"]
    last = 'b0'
    if zooms:
        es = []
        for z in zooms:
            a, b, ramp = float(z['a']), float(z['b']), float(z.get('ramp', 0.8))
            e = f"min(clip((t-{a})/{ramp},0,1),clip(({b}-t)/{ramp},0,1))"
            es.append((f"(({e})*({e})*(3-2*({e})))", z))
        zf = '1+' + '+'.join(f"{float(z.get('z', 1.3)) - 1:.4f}*{e}" for e, z in es)
        # target point (board px) eases from centre to the zoom's point
        px = f"{W / 2}+" + '+'.join(f"({(float(z['x']) - bx) * sx - W / 2:.1f})*{e}" for e, z in es)
        py = f"{H / 2}+" + '+'.join(f"({(float(z['y']) - by) * sy - H / 2:.1f})*{e}" for e, z in es)
        fc.append(f"[b0]scale=w='2*trunc({W}*({zf})/2)':h='2*trunc({H}*({zf})/2)':eval=frame:flags=bicubic,"
                  f"crop={W}:{H}:'clip(({px})*iw/{W}-{W / 2},0,iw-{W})':'clip(({py})*ih/{H}-{H / 2},0,ih-{H})',setsar=1[bz]")
        last = 'bz'
    cs = float(L.get('cam_scale', 1.1))
    cwo, cho = int(cw * cs) // 2 * 2, int(ch * cs) // 2 * 2
    fc.append(f"[s2]crop={cw}:{ch}:{cx}:{cy},scale={cwo}:{cho}:flags=lanczos[cam]")
    inputs = ['-i', src]
    rad, pad, bgc = 36, 40, L.get('bg', '0xF5F3EF')
    def rr(w, h, out, r=rad):  # bg-coloured frame with a transparent rounded hole (gives rounded corners)
        R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color=c={bgc}:s={w}x{h},format=rgba', '-frames:v', '1', '-vf',
              f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(hypot(max(0,{r}-X)+max(0,X-(W-1-{r})),max(0,{r}-Y)+max(0,Y-(H-1-{r}))),{r}),0,255)'", out])
    def shadow(w, h, out, r=rad):
        R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color=c=black:s={w + 2 * pad}x{h + 2 * pad},format=rgba', '-frames:v', '1', '-vf',
              f"geq=r=0:g=0:b=0:a='if(lte(hypot(max(0,{r + pad}-X)+max(0,X-(W-1-{r + pad})),max(0,{r + pad}-Y)+max(0,Y-(H-1-{r + pad}))),{r}),70,0)',gblur=sigma=18", out])
    if L.get('frame'):
        # side by side, nothing overlapping: webcam card bottom-left, board card filling the rest, on a clean background
        m = int(L.get('margin', 40)); r2 = 24
        cxo = m; bxo = cxo + cwo + m; bwo = (W - m - bxo) // 2 * 2
        bho = min(H - 2 * m, int(bwo * bh / bw)) // 2 * 2; byo = (H - bho) // 2   # true board shape, no stretch
        cyo = byo + bho - cho                                                       # webcam bottom lines up with the board's
        Q = {n: os.path.join(R.WORK, n + '.png') for n in ['fcol', 'fbg', 'fcamc', 'fbc', 'fcams', 'fbs']}
        rr(cwo, cho, Q['fcamc'], r2); rr(bwo, bho, Q['fbc'], r2); shadow(cwo, cho, Q['fcams'], r2); shadow(bwo, bho, Q['fbs'], r2)
        # one still background: colour + both card shadows (so the video stream drives the length)
        R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color=c={bgc}:s={W}x{H}', '-i', Q['fbs'], '-i', Q['fcams'], '-frames:v', '1',
              '-filter_complex', f'[0][1]overlay={bxo - pad}:{byo - pad + 10}[a];[a][2]overlay={cxo - pad}:{cyo - pad + 10}', Q['fbg']])
        # cut rounded holes where the cards go: one still frame laid on top (decoded once; looping PNGs made renders crawl)
        def ins(x0, y0, w, h, r):
            return (f"between(X,{x0},{x0 + w - 1})*between(Y,{y0},{y0 + h - 1})*lte(hypot(max(0,{x0 + r}-X)+max(0,X-{x0 + w - 1 - r}),"
                    f"max(0,{y0 + r}-Y)+max(0,Y-{y0 + h - 1 - r})),{r})")
        Q['ffr'] = os.path.join(R.WORK, 'ffr.png')
        R.sh(['ffmpeg', '-y', '-v', 'error', '-i', Q['fbg'], '-frames:v', '1', '-vf',
              f"format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if({ins(bxo, byo, bwo, bho, r2)}+{ins(cxo, cyo, cwo, cho, r2)},0,255)'", Q['ffr']])
        ifr = inputs.count('-i'); inputs += ['-i', Q['ffr']]
        fc.append(f"[{last}]scale={bwo}:{bho}:flags=lanczos,pad={W}:{H}:{bxo}:{byo}:color={bgc}[pb]")
        fc.append(f"[pb][cam]overlay={cxo}:{cyo}[pc];[pc][{ifr}:v]overlay=0:0[n]")
    else:
        fc.append(f"[{last}][cam]overlay=0:{H - cho}[n]")
    last = 'n'
    st['overlays'] = []
    ovs = [o for o in cfg.get('overlays', []) if o.get('part', 1) == k]
    if ovs:
        o = ovs[0]
        ph = source(o['drive_id']); pd = float(R.probe(ph)['format']['duration'])
        at = float(o['at']) + float(o.get('nudge', 0))
        iph = inputs.count('-i'); inputs += ['-i', ph]
        big = float(L.get('big_cam', 2.2))
        bcw, bch = int(cw * big) // 2 * 2, int(ch * big) // 2 * 2
        phh = int(H * 0.915) // 2 * 2; phw = int(phh * 1180 / 2556) // 2 * 2
        gap = 70
        x0 = (W - bcw - phw - gap) // 2; cy0 = (H - bch) // 2; px0, py0 = x0 + bcw + gap, (H - phh) // 2
        P = {n: os.path.join(R.WORK, n + '.png') for n in ['bgp', 'camc', 'phc', 'cams', 'phs']}
        R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'color=c={bgc}:s={W}x{H}', '-frames:v', '1', P['bgp']])
        rr(bcw, bch, P['camc']); rr(phw, phh, P['phc']); shadow(bcw, bch, P['cams']); shadow(phw, phh, P['phs'])
        ip = {}
        for n in ['bgp', 'camc', 'phc', 'cams', 'phs']:
            ip[n] = inputs.count('-i'); inputs += ['-i', P[n]]
        fc.append(f"[s3][{ip['bgp']}:v]overlay=0:0[bg]")
        fc.append(f"[s4]crop={cw}:{ch}:{cx}:{cy},scale={bcw}:{bch}:flags=lanczos,unsharp=5:5:0.5[bigcam]")
        fc.append(f"[{iph}:v]fps=30,scale={phw}:{phh}:flags=lanczos,setsar=1,setpts=PTS-STARTPTS+{at:.3f}/TB[ph]")
        fc.append(f"[bg][{ip['cams']}:v]overlay={x0 - pad}:{cy0 - pad + 14}[q1];[q1][bigcam]overlay={x0}:{cy0}[q2];[q2][{ip['camc']}:v]overlay={x0}:{cy0}[q3]")
        fc.append(f"[q3][{ip['phs']}:v]overlay={px0 - pad}:{py0 - pad + 14}[q4];[q4][ph]overlay={px0}:{py0}:eof_action=pass[q5];[q5][{ip['phc']}:v]overlay={px0}:{py0}[p1]")
        fc.append(f"[n][p1]overlay=0:0:enable='between(t,{at:.3f},{at + pd:.3f})'[out]")
        last = 'out'
        st['overlays'].append({'at': round(at, 2), 'dur': round(pd, 1), 'sync': 'fixed', 'layout': 'split'})
    else:
        fc.append("[s3]nullsink"); fc.append("[s4]nullsink")
    out = os.path.join(R.WORK, f'prep{k}.mp4')
    fs = os.path.join(R.WORK, 'prep_filter.txt'); open(fs, 'w').write(';\n'.join(fc))
    R.sh(['ffmpeg', '-y', '-v', 'error'] + inputs + ['-filter_complex_script', fs, '-map', f'[{last}]', '-map', '0:a',
          '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', '30', '-c:a', 'copy', out])
    return out


def prep_source(src, cfg, k, st):
    """crop the screen recording and lay synced phone recordings over it, in source time (so cutting keeps them in sync)"""
    if cfg.get('layout'):
        return prep_deskcam(src, cfg, k, st)
    crop, ovs = cfg.get('crop'), [o for o in cfg.get('overlays', []) if o.get('part', 1) == k]
    if not crop and not ovs:
        return src
    W, H = 1920, 1080
    inputs, fc, last = ['-i', src], [], '0:v'
    chain = f"[0:v]fps=30,"
    if crop:
        chain += f"crop={crop['w']}:{crop['h']}:{crop['x']}:{crop['y']},"
    fc.append(chain + f"scale={W}:{H}:flags=lanczos,setsar=1[base]"); last = 'base'
    st['overlays'] = []
    for j, o in enumerate(ovs):
        ph = source(o['drive_id'])
        pd = float(R.probe(ph)['format']['duration'])
        at, how = (float(o['at']), 'fixed') if o.get('fixed') else sync_offset(src, ph, float(o['at']), float(o.get('search', 40)))
        if at is None:
            at = float(o['at'])
        at += float(o.get('nudge', 0))
        hh = int(H * float(o.get('h', 0.94))) // 2 * 2
        inputs += ['-i', ph]
        fc.append(f"[{j + 1}:v]fps=30,scale=-2:{hh}:flags=lanczos,setsar=1,setpts=PTS-STARTPTS+{at:.3f}/TB[ph{j}]")
        x = f"(W-w)*{float(o.get('x', 0.5))}"
        fc.append(f"[{last}][ph{j}]overlay=x={x}:y=(H-h)/2:eof_action=pass:enable='between(t,{at:.3f},{at + pd:.3f})'[ov{j}]")
        last = f'ov{j}'
        st['overlays'].append({'at': round(at, 2), 'dur': round(pd, 1), 'sync': how})
    out = os.path.join(R.WORK, f'prep{k}.mp4')
    fs = os.path.join(R.WORK, 'prep_filter.txt'); open(fs, 'w').write(';\n'.join(fc))
    R.sh(['ffmpeg', '-y', '-v', 'error'] + inputs + ['-filter_complex_script', fs, '-map', f'[{last}]', '-map', '0:a',
          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', '30', '-c:a', 'copy', out])
    os.remove(src) if src.startswith(R.WORK) and os.path.exists(src) and cfg.get('free_src') else None
    return out


def zoom_pass(path, zooms):
    """smooth eased push-ins (output seconds): {a, b, z, cx, cy}; 1.2 s ease in and out"""
    if not zooms:
        return
    terms = []
    for zz in zooms:
        a, b, z = float(zz['a']), float(zz['b']), float(zz.get('z', 1.12))
        e = f"min(clip((t-{a})/1.2,0,1),clip(({b}-t)/1.2,0,1))"
        terms.append(f"{z - 1:.4f}*({e})*({e})*(3-2*({e}))")
    zf = '1+' + '+'.join(terms)
    cx, cy = float(zooms[0].get('cx', 0.5)), float(zooms[0].get('cy', 0.5))
    out = path + '.z.mp4'
    vf = (f"scale=w='2*trunc(1920*({zf})/2)':h='2*trunc(1080*({zf})/2)':eval=frame:flags=bicubic,"
          f"crop=1920:1080:'(iw-1920)*{cx}':'(ih-1080)*{cy}',setsar=1")
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', path, '-vf', vf, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
          '-pix_fmt', 'yuv420p', '-r', '30', '-c:a', 'copy', '-movflags', '+faststart', out])
    os.replace(out, path)


# ---------- render one part ----------
def cut_part(src, words, cut, gap, pad_in, pad_out, out):
    info = R.probe(src)
    dur = float(info['format']['duration'])
    v = next(s for s in info['streams'] if s['codec_type'] == 'video')
    ws = [dict(w, cut=(i in cut)) for i, w in enumerate(words)]
    segs = R.keep_segments(ws, dur, gap, pad_in, pad_out)
    fr = 30
    segs = [(round(a * fr) / fr, round(b * fr) / fr) for a, b in segs]
    segs = [(a, b) for a, b in segs if b > a]
    expr = '+'.join(f'between(t,{a - 1 / fr / 2:.4f},{b - 1 / fr / 2:.4f})' for a, b in segs)
    aexpr = '+'.join(f'between(t,{a:.4f},{b - 0.001:.4f})' for a, b in segs)
    w, h = int(v['width']), int(v['height'])
    rot = abs(int(float((v.get('tags') or {}).get('rotate', 0) or 0)))
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd:
            rot = abs(int(sd['rotation']))
    if rot in (90, 270):
        w, h = h, w
    scale = 'scale=1920:-2' if w > 1920 else 'scale=trunc(iw/2)*2:trunc(ih/2)*2'
    # audio: decode once, cut by exact sample positions (timestamps in these files can't be trusted)
    import wave
    wav, cwav, sr = os.path.join(R.WORK, 'full.wav'), os.path.join(R.WORK, 'cut.wav'), 48000
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vn', '-af', 'aresample=48000:async=1:first_pts=0', '-ac', '2', '-ar', str(sr), wav])
    with wave.open(wav, 'rb') as wi, wave.open(cwav, 'wb') as wo:
        wo.setparams(wi.getparams()); n = wi.getnframes()
        for x, y in segs:
            i, j = min(n, round(x * sr)), min(n, round(y * sr))
            wi.setpos(i); data = wi.readframes(j - i)
            need = (round(y * sr) - round(x * sr)) * wi.getsampwidth() * wi.getnchannels()
            wo.writeframes(data + b'\0' * max(0, need - len(data)))
    os.remove(wav)
    fs = os.path.join(R.WORK, 'filter.txt')
    open(fs, 'w').write(f"[0:v]fps={fr},{scale},select='{expr}',setpts=N/{fr}/TB[v]")
    R.sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-i', cwav, '-filter_complex_script', fs, '-map', '[v]', '-map', '1:a',
          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-r', str(fr),
          '-c:a', 'aac', '-b:a', '160k', '-ar', '48000', '-movflags', '+faststart', out])
    os.remove(cwav)
    o = R.probe(out)
    return {'raw_s': round(dur, 1), 'kept_s': round(sum(b - a for a, b in segs), 1), 'pieces': len(segs), 'out_s': round(float(o['format']['duration']), 1),
            'out_streams': [(x['codec_type'], x.get('duration'), x.get('nb_frames')) for x in o['streams']],
            'src': {'start': info['format'].get('start_time'), 'streams': [(x['codec_type'], x.get('codec_name'), x.get('start_time'), x.get('duration'), x.get('r_frame_rate'), x.get('avg_frame_rate')) for x in info['streams']]},
            'first_segs': segs[:3]}


REVIEW = """Below is the transcript of a finished, already-edited course video, split into numbered phrases with their time in the final video.
The raw recording had many retakes; most were removed, but some mistakes may be left. Find what a viewer would notice:
- the same sentence or point said twice close together (a leftover retake): keep the better/later one;
- a sentence that breaks off or restarts;
- a slip of the tongue that he then corrects;
- notes to the editor, off-camera talk, or filler-only phrases.
Do not flag normal repetition used for emphasis, or summaries. Only flag real problems.
Return JSON only: {"issues": [{"ids": [12, 13], "time": "12:34", "issue": "said twice", "drop": [12]}]}
"drop" lists the phrase ids to cut to fix it (empty if it can't be fixed by cutting).

Transcript:
"""


def kept_lines(cfg):
    name, off, out, ids = cfg['name'], 0.0, [], []
    for k in range(1, len(cfg['parts']) + 1):
        words = json.load(open(f'course/{name}/p{k}.words.json'))
        cut = set(json.load(open(f'course/{name}/p{k}.cuts.json')))
        ws = [dict(w, cut=(i in cut)) for i, w in enumerate(words)]
        segs = R.keep_segments(ws, words[-1]['e'] + 5, cfg.get('gap', 0.45), cfg.get('pad_in', 0.1), cfg.get('pad_out', 0.2))
        segs = [(round(a * 30) / 30, round(b * 30) / 30) for a, b in segs]
        segs = [(a, b) for a, b in segs if b > a]
        def to_out(t):
            o = 0.0
            for a, b in segs:
                if t < b:
                    return o + max(0.0, t - a)
                o += b - a
            return o
        kept = [i for i in range(len(words)) if i not in cut]
        kw = [words[i] for i in kept]
        for ph in phrases(kw):
            t = off + to_out(kw[ph[0]]['s'])
            out.append(f'{len(out)}: [{int(t // 60)}:{int(t % 60):02d}] ' + ' '.join(kw[i]['t'] for i in ph))
            ids.append([k, [kept[i] for i in ph]])
        off += sum(b - a for a, b in segs)
    return out, ids


def review(cfg_path):
    import requests
    cfg = json.load(open(cfg_path)); name = cfg['name']
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    lines, ids = kept_lines(cfg)
    key, res, model = os.environ['GEMINI_API_KEY'], [], None
    models = gemini_models()[:4]
    for c0 in range(0, len(lines), 300):
        chunk = lines[c0:c0 + 300]
        for model in models:
            try:
                r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=900,
                                  json={'contents': [{'parts': [{'text': REVIEW + '\n'.join(chunk)}]}],
                                        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                if r.status_code == 429:
                    time.sleep(40); continue
                r.raise_for_status()
                res += json.loads(r.json()['candidates'][0]['content']['parts'][0]['text'])['issues']
                break
            except Exception as e:
                print('review failed', model, e, flush=True)
    json.dump({'model': model, 'issues': res, 'map': ids}, open(os.path.join(outdir, 'review2.json'), 'w'))
    with open(os.path.join(outdir, 'review2.txt'), 'w') as f:
        f.write(f'model {model}; {len(res or [])} issues\n')
        for it in res or []:
            f.write(f"\n[{it.get('time')}] {it.get('issue')}  drop={it.get('drop')}\n")
            for i in it.get('ids', []):
                if 0 <= i < len(lines):
                    f.write(('  CUT ' if i in (it.get('drop') or []) else '      ') + lines[i] + '\n')
    json.dump({'stage': 'review', 'ok': res is not None, 'issues': len(res or [])}, open(os.path.join(outdir, 'status.json'), 'w'))


AUDIT = """You are a strict video editor checking the AUDIO of an edited talking-head video (a young British Muslim man explaining TikTok Shop affiliate). The raw recording had many retakes and the editor tried to remove them; your job is to catch everything that is still wrong. This clip starts at {t0:.0f}s of the final video and lasts {d:.0f}s.
Listen to every second.
1. Write a verbatim transcript of EVERYTHING you hear, including repeated words, restarts, stutters, mumbles, half-words and other voices, as lines "[s] text" where s = seconds from the clip start; start a new line at least every 5 seconds and at every restart.
2. List every problem a viewer would notice:
- repeat: the same phrase, sentence or point said twice close together (a leftover retake). Report the take to CUT (normally the first/worse one) and quote the take that stays.
- restart: he starts a sentence, stops, and starts it again.
- unfinished: a sentence that breaks off and is never completed (the cut chopped it, or he trailed off).
- mumble: unclear or garbled speech, filler noises, words that make no sense.
- slip: a wrong word he then corrects.
- note: talking to the editor or someone off camera ("cut that", "I'll say that again", "thank you" to someone, "hold on").
- jump: an abrupt cut that chops a word or sounds unnatural.
Do not flag deliberate emphasis or normal natural speech. Be thorough: a missed problem is worse than a false alarm.
Return JSON only:
{"transcript": "...", "issues": [{"type": "repeat", "start": 12.3, "end": 15.0, "cut": "exact words to remove", "keep": "the words that stay (for repeats)", "why": "..."}]}
start/end = seconds from the clip start of the part to remove (for unfinished/jump: where it happens)."""


def audit(src, words, cut, opts, outdir, k, cfg):
    """listen to the edit: rebuild its audio exactly, have Gemini hear it chunk by chunk and flag what is still wrong"""
    import cutter, wave, base64, requests
    work = os.path.join(R.WORK, 'audit'); os.makedirs(work, exist_ok=True)
    segs, full, voice, unworded = cutter.plan_segs(src, words, cut, opts, work)
    cwav = os.path.join(work, 'cut.wav'); sm, o = [], 0.0
    with wave.open(full, 'rb') as wi, wave.open(cwav, 'wb') as wo:
        wo.setparams(wi.getparams()); n = wi.getnframes(); sr = wi.getframerate()
        for a, b in segs:
            i, j = min(n, round(a * sr)), min(n, round(b * sr))
            wi.setpos(i); wo.writeframes(wi.readframes(j - i))
            sm.append([round(a, 3), round(b, 3), round(o, 3)]); o += (j - i) / sr
    total = o
    def to_src(t):
        for a, b, oo in sm:
            if t < oo + (b - a):
                return round(a + max(0.0, t - oo), 2)
        return round(sm[-1][1], 2)
    key, models = os.environ['GEMINI_API_KEY'], gemini_models()[:4]
    step, ov = float(cfg.get('audit_chunk', 75)), 6.0
    chunks, t0 = [], 0.0
    while t0 < total - 1:
        d = min(step + ov, total - t0)
        mp3 = os.path.join(work, f'c{int(t0)}.mp3')
        R.sh(['ffmpeg', '-y', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{d:.3f}', '-i', cwav, '-ac', '1', '-ar', '24000', '-b:a', '64k', mp3])
        b64 = base64.b64encode(open(mp3, 'rb').read()).decode()
        res, used = None, None
        for model in models:
            for attempt in range(3):
                try:
                    r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=600,
                                      json={'contents': [{'parts': [{'inline_data': {'mime_type': 'audio/mp3', 'data': b64}}, {'text': AUDIT.replace("{t0:.0f}", f"{t0:.0f}").replace("{d:.0f}", f"{d:.0f}")}]}],
                                            'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                    if r.status_code == 429:
                        time.sleep(30); continue
                    r.raise_for_status()
                    res = json.loads(r.json()['candidates'][0]['content']['parts'][0]['text']); used = model
                    break
                except Exception as e:
                    print('audit chunk failed', model, e, flush=True); time.sleep(5)
            if res is not None:
                break
        res = res or {'transcript': '', 'issues': [], 'failed': True}
        if isinstance(res, list):
            res = {'transcript': '', 'issues': res}
        for it in res.get('issues', []):
            try:
                s_, e_ = float(it.get('start', 0)) + t0, float(it.get('end', it.get('start', 0))) + t0
                it['out'] = [round(s_, 1), round(e_, 1)]; it['src'] = [to_src(s_), to_src(e_)]
            except Exception:
                pass
        chunks.append({'t0': round(t0, 1), 'dur': round(d, 1), 'model': used, **res})
        t0 += step
    # words kept, with output times, to pin down exact cut points
    kw = []
    for i, w_ in enumerate(words):
        if i in cut:
            continue
        for a, b, oo in sm:
            if a - 0.01 <= w_['s'] < b:
                kw.append([i, w_['t'], round(w_['s'], 2), round(oo + w_['s'] - a, 2)]); break
    uw = []
    for u in unworded:
        for a, b, oo in sm:
            if a - 0.01 <= u['a'] < b:
                uw.append(dict(u, out=round(oo + u['a'] - a, 2))); break
    json.dump({'total': round(total, 1), 'segs': sm, 'chunks': chunks, 'kept_words': kw, 'unworded': uw}, open(os.path.join(outdir, f'p{k}.audit.json'), 'w'))
    with open(os.path.join(outdir, f'p{k}.audit.txt'), 'w') as f:
        nis = sum(len(c.get('issues', [])) for c in chunks)
        f.write(f'final {total:.1f}s; {nis} issues; {len(uw)} kept stretches with no transcript\n')
        for c in chunks:
            for it in c.get('issues', []):
                f.write('\n[%s out | src %s] %s: cut "%s" keep "%s" (%s)\n' % (it.get('out'), it.get('src'), it.get('type'), it.get('cut'), it.get('keep', ''), it.get('why', '')))
        f.write('\n\n==== transcripts ====\n')
        for c in chunks:
            f.write('\n--- %ss (%s) ---\n%s\n' % (c['t0'], c.get('model'), c.get('transcript', '')))
    return {'total': round(total, 1), 'issues': sum(len(c.get('issues', [])) for c in chunks), 'unworded': len(uw)}


def part(cfg_path, k):
    cfg = json.load(open(cfg_path)); name = cfg['name']
    job = str(k); bits = job.split(':'); k = int(bits[0])
    chunk = (int(bits[1]), int(bits[2])) if len(bits) == 3 else None
    tag = f'p{k}' + (f'c{chunk[0]}' if chunk else '')
    p = cfg['parts'][k - 1]
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    st = {'part': k, 'job': job, 'stage': cfg['stage'], 'started': time.strftime('%H:%M:%S')}
    try:
        # listening stages can run on a small audio copy while the full video is still uploading
        src = source(p['audio'] if p.get('audio') and cfg['stage'] in ('transcribe', 'audit') else p['drive_id'])
        if cfg['stage'] == 'transcribe':
            words = R.words_from_audio(R.load_wav16(src, 'a.wav'))
            json.dump(words, open(os.path.join(outdir, f'p{k}.words.json'), 'w'))
            model, ph, lines, drop = decide(words)
            cut = sorted({i for kk in drop for i in ph[kk]} | {i for i, w in enumerate(words) if w['t'].lower().strip('.,?!') in FILLERS})
            json.dump(cut, open(os.path.join(outdir, f'p{k}.cuts.json'), 'w'))
            with open(os.path.join(outdir, f'p{k}.review.txt'), 'w') as f:
                f.write(f'model {model}; {len(drop)} of {len(ph)} phrases dropped\n')
                for kk, l in enumerate(lines):
                    f.write(('DROP ' if kk in drop else '     ') + l + (f'   <{drop[kk]}>' if kk in drop else '') + '\n')
            st.update(words=len(words), phrases=len(ph), dropped=len(drop), model=model)
        else:
            import cutter
            words = json.load(open(f'course/{name}/p{k}.words.json'))
            cut = set(json.load(open(f'course/{name}/p{k}.cuts.json')))
            out = os.path.join(R.WORK, f'p{k}.mp4')
            opts = {'lead_in': cfg.get('lead_in', 0.0) if k == 1 else 0.0,
                    'cards': [c for c in cfg.get('cards', []) if c['part'] == k],
                    'marks': [m for m in cfg.get('marks', []) if m['part'] == k],
                    'cut_ranges': [r for r in cfg.get('cut_ranges', []) if len(r) == 2 or r[2] == k]}
            opts['cut_ranges'] = [r[:2] + r[3:] for r in opts['cut_ranges']]
            if cfg['stage'] == 'audit':
                st['audit'] = audit(src, words, cut, opts, outdir, k, cfg)
                raise StopIteration
            if cfg['stage'] == 'sample':
                opts['sample'] = cfg['sample']
            if chunk:
                opts['chunk'] = chunk
            src = prep_source(src, cfg, k, st)
            os.environ['CUT_CRF'] = str(cfg.get('crf', 19))
            st['result'] = cutter.cut_part2(src, words, cut, opts, out)
            if k == 1 and cfg['stage'] != 'sample' and not cfg.get('layout'):
                zoom_pass(out, cfg.get('zooms'))
            if cfg['stage'] == 'sample':
                c = cfg['sample']['card']
                st['drive'] = drive_put(out, f'Transition sample (module {c}).mp4', cfg.get('folder', name))
                R.sh(['ffmpeg', '-y', '-v', 'error', '-i', out, '-vf', 'scale=-2:540', '-c:v', 'libx264', '-preset', 'veryfast', '-b:v', '900k',
                      '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', os.path.join(outdir, 'sample-preview.mp4')])
            else:
                st['drive'] = drive_put(out, f'{name} - {tag}.mp4', cfg.get('folder', name) + ' (parts)')
        st['ok'] = True
    except StopIteration:  # audit stage: nothing to render
        st['ok'] = True
    except Exception as e:
        st['ok'] = False; st['error'] = f'{type(e).__name__}: {e}'; st['trace'] = traceback.format_exc()[-2500:]
    st['finished'] = time.strftime('%H:%M:%S')
    json.dump(st, open(os.path.join(outdir, f'{tag}.status.json'), 'w'), indent=1)
    print(json.dumps({x: y for x, y in st.items() if x != 'trace'}), flush=True)


def finish(cfg_path, partdir):
    cfg = json.load(open(cfg_path)); name = cfg['name']
    outdir = os.path.join(R.OUT, name); os.makedirs(outdir, exist_ok=True)
    tags = []
    for j in (cfg.get('only') or list(range(1, len(cfg['parts']) + 1))):
        b = str(j).split(':'); tags.append(f'p{b[0]}' + (f'c{b[1]}' if len(b) == 3 else ''))
    sts = [json.load(open(os.path.join(partdir, f'{t}.status.json'))) if os.path.exists(os.path.join(partdir, f'{t}.status.json')) else {'job': t, 'ok': False, 'error': 'no status'}
           for t in tags]
    st = {'stage': cfg['stage'], 'parts': sts}
    try:
        if cfg['stage'] == 'render':
            if not all(s.get('ok') for s in sts):
                raise RuntimeError('Some parts failed; not joining.')
            os.makedirs(R.WORK, exist_ok=True)
            lst = os.path.join(R.WORK, 'list.txt')
            with open(lst, 'w') as f:
                for s in sts:
                    f.write(f"file '{drive_get(s['drive'], os.path.join(R.WORK, 'j_' + str(s['job']).replace(':', '_') + '.mp4'))}'\n")
            final = os.path.join(R.WORK, 'final.mp4')
            R.sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', final])
            st['final_s'] = round(float(R.probe(final)['format']['duration']), 1)
            st['final_mb'] = round(os.path.getsize(final) / 1048576)
            off, chap = 0.0, []
            for s_ in sts:
                for m in s_['result'].get('marks', []):
                    chap.append((off + m['t'], m['label']))
                off += s_['result']['out_s']
            def fmt(x):
                x = int(x); return f'{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}' if x >= 3600 else f'{x // 60}:{x % 60:02d}'
            st['chapters'] = '\n'.join(f'{fmt(t)} {l}' for t, l in sorted(chap))
            open(os.path.join(outdir, 'chapters.txt'), 'w').write(st['chapters'] + '\n')
            for s_ in sts:  # free the space first: the pieces are already joined locally
                drive_delete(s_['drive'])
            for f_ in os.listdir(R.WORK):
                if f_.startswith('j_'):
                    os.remove(os.path.join(R.WORK, f_))
            st['drive'] = drive_put(final, cfg.get('file', name + '.mp4'), cfg.get('folder', name))
        st['ok'] = True
    except Exception as e:
        st['ok'] = False; st['error'] = f'{type(e).__name__}: {e}'; st['trace'] = traceback.format_exc()[-2500:]
    json.dump(st, open(os.path.join(outdir, 'status.json'), 'w'), indent=1)
    print(json.dumps({x: y for x, y in st.items() if x != 'trace'})[:3000], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'review':
        review(sys.argv[2])
    elif sys.argv[1] == 'part':
        part(sys.argv[2], sys.argv[3])
    else:
        finish(sys.argv[2], sys.argv[3])
