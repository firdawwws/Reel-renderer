"""Analysis steps for sound effects + b-roll editing.

step "sfxlib": list a Drive folder of sound effects (recursively), measure + tag every sound -> sfx.json
step "ref":    study a reference edit: scene cuts, dense labelled frames, speech words,
               transients (sound-effect hits) and which library sounds it uses (waveform match) -> ref.json, ref_*.jpg
step "broll":  list a Drive folder of b-roll, measure videos, one labelled contact sheet -> broll.json, broll.jpg
"""
import json, os, subprocess, glob
import numpy as np

WORK = os.environ.get('WORK', '/tmp/reel')
ROOT = os.path.dirname(os.path.abspath(__file__))
AUDIO_EXT = ('.mp3', '.wav', '.m4a', '.aac', '.aif', '.aiff', '.ogg', '.flac', '.opus')
VIDEO_EXT = ('.mov', '.mp4', '.m4v', '.webm', '.mkv')
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.heic', '.webp')

LABELS = ['whoosh', 'swoosh transition', 'riser', 'cinematic impact boom', 'deep bass hit', 'sub drop', 'braam', 'punch',
          'metallic hit', 'glitch', 'mouse click', 'keyboard typing', 'pop', 'bubble pop', 'ding', 'bell', 'chime', 'sparkle',
          'camera shutter', 'alarm', 'alarm clock ringing', 'notification sound', 'cash register', 'coins', 'record scratch',
          'drum hit', 'cymbal crash', 'heartbeat', 'clock ticking', 'explosion', 'laughing', 'crowd cheering', 'applause',
          'man speaking', 'meme sound effect', 'cartoon sound', 'fart', 'scream', 'music', 'rumble', 'wind', 'swipe',
          'error buzzer', 'tape rewind', 'vinyl stop', 'slow motion', 'gunshot', 'car engine', 'door slam', 'phone vibrating']


def sh(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def drive_list(folder, recursive=True):
    import requests
    from course import drive_token
    tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}
    out, todo = [], [(folder, '')]
    while todo:
        fid, path = todo.pop()
        pt = None
        while True:
            r = requests.get('https://www.googleapis.com/drive/v3/files', headers=h, timeout=60, params={
                'q': f"'{fid}' in parents and trashed=false", 'pageSize': 1000, 'pageToken': pt, 'supportsAllDrives': 'true',
                'includeItemsFromAllDrives': 'true', 'fields': 'nextPageToken,files(id,name,mimeType,size)'}).json()
            for f in r.get('files', []):
                if f['mimeType'] == 'application/vnd.google-apps.folder':
                    if recursive:
                        todo.append((f['id'], path + f['name'] + '/'))
                else:
                    f['path'] = path + f['name']; out.append(f)
            pt = r.get('nextPageToken')
            if not pt:
                break
    return sorted(out, key=lambda f: f['path'].lower())


def fetch(fid, name):
    from course import drive_get
    d = os.path.join(WORK, 'dl'); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, fid + os.path.splitext(name)[1].lower())
    if not os.path.exists(p) or os.path.getsize(p) < 100:
        drive_get(fid, p)
    return p


def decode(path, sr, start=None, dur=None):
    cmd = ['ffmpeg', '-v', 'error']
    if start is not None:
        cmd += ['-ss', f'{max(0, start):.3f}']
    if dur is not None:
        cmd += ['-t', f'{dur:.3f}']
    cmd += ['-i', path, '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-']
    r = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def db(x):
    return round(float(20 * np.log10(max(x, 1e-9))), 1)


def features(a, sr):
    """Plain measurements a human editor would care about."""
    if len(a) < sr * 0.02:
        return {'dur': round(len(a) / sr, 2)}
    peak = float(np.max(np.abs(a)))
    hop = int(sr * 0.01)
    env = np.sqrt(np.convolve(a ** 2, np.ones(hop) / hop, mode='same'))[::hop]
    above = np.where(env > peak * 0.05)[0]
    start = above[0] * 0.01 if len(above) else 0
    end = above[-1] * 0.01 if len(above) else len(a) / sr
    pk = int(np.argmax(env)) * 0.01
    spec = np.abs(np.fft.rfft(a[:sr * 4] * np.hanning(min(len(a), sr * 4))))
    fr = np.fft.rfftfreq(min(len(a), sr * 4), 1 / sr)
    tot = spec.sum() + 1e-9
    return {'dur': round(len(a) / sr, 2), 'sound_s': round(end - start, 2), 'lead_silence_s': round(start, 2),
            'attack_s': round(max(0, pk - start), 2), 'peak_db': db(peak), 'rms_db': db(float(np.sqrt(np.mean(a ** 2)))),
            'centroid_hz': int((spec * fr).sum() / tot), 'low_pct': int(100 * spec[fr < 150].sum() / tot),
            'high_pct': int(100 * spec[fr > 4000].sum() / tot),
            'shape': 'hit' if pk - start < 0.08 else ('swell' if pk > (end - start) * 0.6 else 'mid')}


_clap = {}

def clap_tags(clips, labels=LABELS, top=3):
    """clips: list of 48 kHz mono arrays -> top labels each (zero-shot CLAP)."""
    import torch
    from transformers import ClapModel, ClapProcessor
    if 'm' not in _clap:
        _clap['m'] = ClapModel.from_pretrained('laion/clap-htsat-unfused').eval()
        _clap['p'] = ClapProcessor.from_pretrained('laion/clap-htsat-unfused')
    m, p = _clap['m'], _clap['p']
    with torch.no_grad():
        t = p(text=[f'the sound of {l}' for l in labels], return_tensors='pt', padding=True)
        te = m.get_text_features(**t); te = te / te.norm(dim=-1, keepdim=True)
        res = []
        for i in range(0, len(clips), 16):
            batch = [c[:48000 * 10] if len(c) > 4800 else np.pad(c, (0, 4800)) for c in clips[i:i + 16]]
            try:
                a = p(audios=batch, sampling_rate=48000, return_tensors='pt', padding=True)
            except TypeError:
                a = p(audio=batch, sampling_rate=48000, return_tensors='pt', padding=True)
            ae = m.get_audio_features(**a); ae = ae / ae.norm(dim=-1, keepdim=True)
            sims = (ae @ te.T * 100).softmax(dim=-1).numpy()
            for s in sims:
                idx = np.argsort(-s)[:top]
                res.append([[labels[j], round(float(s[j]), 2)] for j in idx])
    return res


# ---------------- sound effect library ----------------
def sfxlib(job, outdir, status):
    files = [f for f in drive_list(job['folder']) if f['name'].lower().endswith(AUDIO_EXT) or f['mimeType'].startswith('audio/')]
    status['found'] = len(files)
    lib, clips, errs = [], [], []
    for f in files[:int(job.get('max', 600))]:
        try:
            p = fetch(f['id'], f['name'])
            a16 = decode(p, 16000)
            a48 = decode(p, 48000)
            ent = {'id': f['id'], 'path': f['path'], **features(a16, 16000)}
            np.save(os.path.join(WORK, 'dl', f['id'] + '.npy'), a16)
            lib.append(ent); clips.append(a48)
        except Exception as e:
            errs.append(f"{f['path']}: {e}"[:200])
    for ent, tags in zip(lib, clap_tags(clips)):
        ent['tags'] = tags
    json.dump(lib, open(os.path.join(outdir, 'sfx.json'), 'w'), indent=0)
    # compact one-line-per-sound list, easy to read
    lines = [f"{i}\t{e['path']}\t{e.get('dur')}s\t{e.get('shape')}\tpk{e.get('peak_db')}\tlow{e.get('low_pct')}%\thi{e.get('high_pct')}%\t"
             + ', '.join(t[0] for t in e.get('tags', [])) for i, e in enumerate(lib)]
    open(os.path.join(outdir, 'sfx.txt'), 'w').write('\n'.join(lines))
    status['sounds'] = len(lib); status['errors'] = errs[:20]
    return lib


# ---------------- reference edit ----------------
def match_library(ref, lib_dir, lib, sr=16000, thr=0.3):
    """Normalised cross-correlation of each library sound's attack against the reference audio."""
    n = len(ref)
    hits = []
    csum = np.concatenate([[0], np.cumsum(ref.astype(np.float64) ** 2)])
    for e in lib:
        p = os.path.join(lib_dir, e['id'] + '.npy')
        if not os.path.exists(p):
            continue
        a = np.load(p)
        st = int(e.get('lead_silence_s', 0) * sr)
        t = a[st:st + int(sr * 0.8)].astype(np.float64)
        if len(t) < sr * 0.05 or np.sqrt(np.mean(t ** 2)) < 1e-4:
            continue
        t = t - t.mean()
        L = len(t); N = 1 << int(np.ceil(np.log2(n + L)))
        c = np.fft.irfft(np.fft.rfft(ref, N) * np.conj(np.fft.rfft(t, N)), N)[:n - L]
        en = np.sqrt(np.maximum(csum[L:n] - csum[:n - L], 1e-12)) * np.sqrt((t ** 2).sum())
        ncc = c / en
        idx = np.where(ncc > thr)[0]
        last = -10 ** 9
        for i in idx[np.argsort(-ncc[idx])]:
            if any(abs(i - h) < sr * 0.3 for h in [x[0] for x in hits if x[2] == e['id']]):
                continue
            hits.append((int(i), float(ncc[i]), e['id'], e['path']))
            if sum(1 for x in hits if x[2] == e['id']) > 12:
                break
    out = [{'t': round((i - 0) / sr + 0, 2), 'score': round(s, 2), 'id': fid, 'path': path} for i, s, fid, path in hits]
    # several sounds may match one spot: keep the best per 0.25 s
    out.sort(key=lambda h: -h['score'])
    kept = []
    for h in out:
        if all(abs(h['t'] - k['t']) > 0.25 for k in kept):
            kept.append(h)
    return sorted(kept, key=lambda h: h['t'])


def transients(a, sr=16000):
    """Sudden energy rises (cuts, hits, whooshes) in the reference audio."""
    hop, win = int(sr * 0.01), int(sr * 0.04)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(a, (0, win)), win)[::hop] * np.hanning(win)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    flux = np.maximum(np.diff(np.log1p(spec * 10), axis=0), 0).sum(axis=1)
    flux = np.convolve(flux, np.ones(3) / 3, mode='same')
    thr = np.median(flux) + 3.0 * np.std(flux)
    peaks = [i for i in range(1, len(flux) - 1) if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]]
    out, last = [], -1
    for i in peaks:
        if i - last > 15:
            out.append({'t': round((i + 1) * 0.01, 2), 'strength': round(float(flux[i] / thr), 2)}); last = i
    return out


def frame_sheets(src, outdir, dur, fps, prefix, cols=6, rows=5, w=180):
    from PIL import Image, ImageDraw, ImageFont
    d = os.path.join(WORK, prefix + '_frames'); os.makedirs(d, exist_ok=True)
    for f in glob.glob(d + '/*.jpg'):
        os.remove(f)
    sh(['ffmpeg', '-y', '-i', src, '-vf', f'fps={fps},scale={w}:-2', '-q:v', '5', d + '/%05d.jpg'])
    fs = sorted(glob.glob(d + '/*.jpg'))
    font = ImageFont.truetype(os.path.join(ROOT, 'fonts', 'inter-latin-700-normal.woff'), 16)
    sheets = []
    per = cols * rows
    for k in range(0, len(fs), per):
        ims = [Image.open(f) for f in fs[k:k + per]]
        fw, fh = ims[0].size
        sheet = Image.new('RGB', (cols * fw, -(-len(ims) // cols) * (fh + 20)), 'white')
        dr = ImageDraw.Draw(sheet)
        for j, im in enumerate(ims):
            x, y = (j % cols) * fw, (j // cols) * (fh + 20)
            sheet.paste(im, (x, y + 20))
            dr.text((x + 4, y + 1), f'{(k + j) / fps:.1f}s', fill='black', font=font)
        p = os.path.join(outdir, f'{prefix}_{k // per:02d}.jpg'); sheet.save(p, quality=70); sheets.append(os.path.basename(p))
    return sheets


def scene_cuts(src, thr=0.22):
    r = subprocess.run(['ffmpeg', '-i', src, '-vf', f"select='gt(scene,{thr})',showinfo", '-f', 'null', '-'], capture_output=True, text=True)
    import re
    return [round(float(m), 2) for m in re.findall(r'pts_time:([\d.]+)', r.stderr)]


def ref(job, src, outdir, status, lib=None):
    import render
    info = render.probe(src)
    dur = float(info['format']['duration'])
    v = next(s for s in info['streams'] if s['codec_type'] == 'video')
    status['ref'] = {'dur': round(dur, 2), 'w': v.get('width'), 'h': v.get('height'), 'fps': v.get('avg_frame_rate')}
    a16 = decode(src, 16000)
    words = render.words_from_audio(a16)
    cuts = scene_cuts(src)
    tr = transients(a16)
    # label each transient with CLAP, and say whether it sits on speech
    a48 = decode(src, 48000)
    clips = [a48[int(max(0, t['t'] - 0.1) * 48000):int((t['t'] + 1.2) * 48000)] for t in tr]
    for t, tags in zip(tr, clap_tags(clips) if clips else []):
        t['tags'] = tags
        t['on_speech'] = any(w['s'] - 0.05 <= t['t'] <= w['e'] + 0.05 for w in words)
        t['near_cut'] = min([abs(t['t'] - c) for c in cuts] or [9]) < 0.15
    # music bed? CLAP on 5 s windows
    wins = [a48[int(s * 48000):int((s + 5) * 48000)] for s in np.arange(0, max(dur - 1, 0.1), 5)]
    bed = clap_tags(wins, ['speech only', 'speech with background music', 'music only', 'silence'], top=2) if wins else []
    if lib is None and job.get('sfx_job'):
        lib = json.load(open(os.path.join(os.environ.get('OUT', ''), job['sfx_job'], 'sfx.json')))
    matches = match_library(a16, os.path.join(WORK, 'dl'), lib) if lib else []
    sheets = frame_sheets(src, outdir, dur, float(job.get('fps', 4)), 'ref')
    json.dump({'words': words, 'cuts': cuts, 'transients': tr, 'music_bed': bed, 'library_matches': matches, 'sheets': sheets},
              open(os.path.join(outdir, 'ref.json'), 'w'), indent=0)
    status.update({'words': len(words), 'cuts': len(cuts), 'transients': len(tr), 'matches': len(matches), 'sheets': sheets})


# ---------------- b-roll folder ----------------
def broll(job, outdir, status):
    from PIL import Image, ImageDraw, ImageFont
    import render
    try:
        import pillow_heif; pillow_heif.register_heif_opener()
    except Exception as e:
        status['heif'] = str(e)[:100]
    files = [f for f in drive_list(job['folder'], recursive=False) if f['name'].lower().endswith(VIDEO_EXT + IMAGE_EXT)]
    font = ImageFont.truetype(os.path.join(ROOT, 'fonts', 'inter-latin-700-normal.woff'), 15)
    items, tiles = [], []
    for i, f in enumerate(files):
        ent = {'n': i, 'id': f['id'], 'name': f['name'], 'mb': round(int(f.get('size', 0)) / 1048576, 1)}
        try:
            p = fetch(f['id'], f['name'])
            if f['name'].lower().endswith(VIDEO_EXT):
                inf = render.probe(p)
                vs = next(s for s in inf['streams'] if s['codec_type'] == 'video')
                d = float(inf['format']['duration'])
                rot = next((sd.get('rotation') for sd in vs.get('side_data_list', []) if 'rotation' in sd), 0)
                ent.update({'type': 'video', 'dur': round(d, 1), 'w': vs.get('width'), 'h': vs.get('height'), 'rot': rot, 'fps': vs.get('avg_frame_rate')})
                strip = []
                for q in (0.1, 0.4, 0.7, 0.95):
                    fp = os.path.join(WORK, f'br{i}_{q}.jpg')
                    sh(['ffmpeg', '-y', '-ss', f'{d * q:.2f}', '-i', p, '-frames:v', '1', '-vf', 'scale=-2:200', fp])
                    strip.append(Image.open(fp).convert('RGB'))
                tw = sum(s.width for s in strip)
                tile = Image.new('RGB', (tw, 200)); x = 0
                for s in strip:
                    tile.paste(s, (x, 0)); x += s.width
            else:
                im = Image.open(p)
                from PIL import ImageOps
                im = ImageOps.exif_transpose(im).convert('RGB')
                ent.update({'type': 'image', 'w': im.width, 'h': im.height})
                im.thumbnail((400, 200)); tile = im
                if not f['name'].lower().endswith(('.jpg', '.jpeg', '.png')):  # renderer-friendly copy
                    jp = os.path.join(WORK, 'dl', f['id'] + '.jpg')
                    Image.open(p).convert('RGB').save(jp, quality=92)
            tiles.append((ent, tile))
        except Exception as e:
            ent['error'] = str(e)[:150]
        items.append(ent)
    # one labelled sheet
    W = 1400; y = 0; rows = []
    for ent, t in tiles:
        rows.append((ent, t)); y += t.height + 22
    sheet = Image.new('RGB', (W, max(y, 10)), 'white'); dr = ImageDraw.Draw(sheet); y = 0
    for ent, t in rows:
        dr.text((4, y + 2), f"#{ent['n']} {ent['name']} {ent.get('dur', '')}{'s' if ent.get('dur') else ''}", fill='black', font=font)
        sheet.paste(t.crop((0, 0, min(t.width, W), t.height)), (0, y + 20)); y += t.height + 22
    sheet.save(os.path.join(outdir, 'broll.jpg'), quality=65)
    json.dump(items, open(os.path.join(outdir, 'broll.json'), 'w'), indent=0)
    status['items'] = len(items)
