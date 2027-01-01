#!/usr/bin/env python3
"""Reel renderer v2.

jobs/<id>.json
  step "transcribe": word timings aligned to the audio (faster-whisper + WhisperX alignment) -> words.json
  step "render":     cut retakes + dead air, captions, hook -> final.mp4, preview.mp4 (small), sheet.jpg, check
Outputs go to OUT/<id>/ with status.json.
"""
import json, math, os, re, subprocess, sys, time, glob, traceback, difflib

W, H, FPS = 1080, 1920, 30
ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/reel')
OUT = os.environ.get('OUT', os.path.join(ROOT, 'out'))
SFX_AUTO = {}
FONT_DIR = os.environ.get('FONT_DIR', os.path.join(ROOT, 'fonts'))


def sh(cmd):
    print('+', ' '.join(cmd)[:400], flush=True)
    subprocess.run(cmd, check=True)


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', path], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def get_video(drive_id):
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, f'src-{drive_id}')
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    if os.environ.get('DRIVE_UPLOAD_URL'):
        try:
            from course import drive_get
            drive_get(drive_id, path)
        except Exception as e:
            print('token download failed, trying public link:', e)
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        import gdown
        gdown.download(id=drive_id, output=path, quiet=False)
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        raise RuntimeError('Could not download the Drive file. Is it shared as "anyone with the link"?')
    return path


def get_url(url):
    """a video from a web link (Instagram, YouTube, TikTok, Reddit...) via yt-dlp, downloaded on the runner"""
    import hashlib
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, 'url-' + hashlib.md5(url.encode()).hexdigest()[:10] + '.mp4')
    if not (os.path.exists(path) and os.path.getsize(path) > 1000):
        sh(['yt-dlp', '-q', '--no-playlist', '-f', 'bv*+ba/b', '--merge-output-format', 'mp4', '-o', path, url])
    return path


def join_videos(ids):
    """Several phone clips of one video, in play order, joined into one source (same size/fps)."""
    out = os.path.join(WORK, 'joined-' + '-'.join(i[:6] for i in ids) + '.mp4')
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return out
    parts = [get_video(i) for i in ids]
    v0 = next(s for s in probe(parts[0])['streams'] if s['codec_type'] == 'video')
    num, den = (v0.get('r_frame_rate') or '30/1').split('/'); fps = round(float(num) / float(den))
    fps = 60 if fps > 45 else 30
    ins, fc = [], ''
    for k, p in enumerate(parts):
        ins += ['-i', p]
        fc += f'[{k}:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps={fps},format=yuv420p[v{k}];[{k}:a]aresample=48000,aformat=channel_layouts=stereo[a{k}];'
    fc += ''.join(f'[v{k}][a{k}]' for k in range(len(parts))) + f'concat=n={len(parts)}:v=1:a=1[v][a]'
    sh(['ffmpeg', '-y', '-v', 'error', *ins, '-filter_complex', fc, '-map', '[v]', '-map', '[a]',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '15', '-c:a', 'aac', '-b:a', '192k', out])
    return out


def load_wav16(src, name):
    import wave, numpy as np
    wav = os.path.join(WORK, name)
    sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vn', '-ac', '1', '-ar', '16000', wav])
    with wave.open(wav, 'rb') as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


# ---------- speech to words (aligned to the audio) ----------
_models = {}

def speech_chunks(audio, sr=16000, min_pause=1.0, max_len=20.0):
    """Split at pauses: returns [(start, end)] seconds covering the speech, each at most max_len."""
    import numpy as np
    hop = int(sr * 0.02)
    n = len(audio) // hop
    if n == 0:
        return [(0, len(audio) / sr)]
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    floor, loud = np.percentile(db, 15), np.percentile(db, 95)
    voiced = db > floor + 0.3 * (loud - floor)
    runs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, n])
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) * 0.02 < min_pause:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    chunks = []
    for a, b in merged:
        a, b = max(0, a * 0.02 - 0.25), min(len(audio) / sr, b * 0.02 + 0.25)
        if b - a < 0.15:
            continue
        if chunks and b - chunks[-1][0] <= max_len and a - chunks[-1][1] < 0.3:
            chunks[-1][1] = b
        else:
            while b - a > max_len:
                chunks.append([a, a + max_len]); a += max_len
            chunks.append([a, b])
    return [tuple(c) for c in chunks] or [(0, len(audio) / sr)]

def words_from_audio(audio):
    from faster_whisper import WhisperModel
    from whisperx.alignment import load_align_model, align
    if 'asr' not in _models:
        _models['asr'] = WhisperModel(os.environ.get('WHISPER', 'small.en'), device='cpu', compute_type='int8')
        _models['align'] = load_align_model('en', 'cpu')
    # transcribe each stretch of speech on its own, so repeated takes don't get merged or dropped
    segs = []
    for a, b in speech_chunks(audio):
        part, _ = _models['asr'].transcribe(audio[int(a * 16000):int(b * 16000)], language='en', vad_filter=False, condition_on_previous_text=False, beam_size=5)
        for s in part:
            if s.text.strip():
                segs.append({'start': a + s.start, 'end': min(b, a + s.end), 'text': s.text.strip()})
    model, meta = _models['align']
    res = align(segs, model, meta, audio, 'cpu', return_char_alignments=False)
    words = []
    for sg in res['segments']:
        for w in sg.get('words', []):
            t = (w.get('word') or '').strip()
            if t:
                if len(t) > 2 and t.isupper():
                    t = t.lower()
                words.append({'t': t, 's': w.get('start'), 'e': w.get('end')})
    # numbers can come back without times: fill from neighbours
    for i, w in enumerate(words):
        if w['s'] is None or w['e'] is None:
            prev_e = next((words[j]['e'] for j in range(i - 1, -1, -1) if words[j]['e'] is not None), 0)
            next_s = next((words[j]['s'] for j in range(i + 1, len(words)) if words[j]['s'] is not None), prev_e + 0.4)
            w['s'] = w['s'] if w['s'] is not None else prev_e
            w['e'] = w['e'] if w['e'] is not None else max(w['s'] + 0.1, next_s)
        w['s'], w['e'] = round(float(w['s']), 3), round(float(w['e']), 3)
    return words


# ---------- cut list ----------
def keep_segments(words, dur, gap, pad_in, pad_out):
    segs, cur = [], None
    for i, w in enumerate(words):
        if w.get('cut'):
            if cur:
                segs.append(cur); cur = None
            continue
        prev_cut = words[i - 1]['e'] if i > 0 and words[i - 1].get('cut') else 0
        next_cut = words[i + 1]['s'] if i < len(words) - 1 and words[i + 1].get('cut') else dur
        s = max(w['s'] - pad_in, prev_cut, 0)
        e = min(w['e'] + pad_out, next_cut, dur)
        if cur and s - cur[1] <= gap:
            cur[1] = max(cur[1], e)
        else:
            if cur:
                segs.append(cur)
            cur = [s, e]
    if cur:
        segs.append(cur)
    out = []
    for s, e in segs or [[0, dur]]:
        s, e = math.floor(s * FPS) / FPS, math.ceil(e * FPS) / FPS
        if e - s >= 2 / FPS:
            out.append([round(s, 4), round(e, 4)])
    return out


def src_to_out(t, segs):
    o = 0.0
    for s, e in segs:
        if t < s:
            return o
        if t <= e:
            return o + (t - s)
        o += e - s
    return o


def caption_groups(words, n, max_gap=0.5):
    groups, cur = [], []
    by_hand = any(w.get('br') for w in words)  # lines chosen by hand: a word with "br" ends its line
    def flush():
        nonlocal cur
        if cur:
            groups.append(cur); cur = []
    for w in words:
        if w.get('cut'):
            flush(); continue
        if not w['t'].strip():
            continue
        if cur and w['s'] - cur[-1]['e'] > max_gap:
            flush()
        cur.append(w)
        if (w.get('br') if by_hand else (len(cur) >= n or re.search(r'[.?!,;:]$', w['t']))):
            flush()
    flush()
    return [{'text': re.sub(r'[.,;:]$', '', ' '.join(w['t'] for w in g)), 's': g[0]['s'], 'e': g[-1]['e']} for g in groups]


# ---------- drawing ----------
FONT_JOB = None  # a job can pick its caption font from fonts/ ("font": "figtree-latin-700-normal.woff" is the Instagram-like one)


def font(weight, size, italic=False):
    from PIL import ImageFont
    if FONT_JOB and not italic:
        return ImageFont.truetype(os.path.join(ROOT, 'fonts', os.path.basename(FONT_JOB)), size)
    n = 'inter-latin-800-normal.woff' if weight >= 800 else 'inter-latin-700-normal.woff'
    if italic:
        n = 'inter-latin-800-italic.woff'
    p = os.path.join(FONT_DIR, n)
    if os.path.exists(p):
        return ImageFont.truetype(p, size)
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)


def wrap(draw, text, f, max_w):
    lines = []
    for para in text.split('\n'):
        cur = ''
        for word in para.split():
            t = (cur + ' ' + word).strip()
            if cur and draw.textlength(t, font=f) > max_w:
                lines.append(cur); cur = word
            else:
                cur = t
        if cur:
            lines.append(cur)
    return lines


def text_png(path, text, style, size, cy_pct, dark=False, italic=False, cx_pct=50, max_w=None, color=(255, 255, 255, 255)):
    from PIL import Image, ImageDraw
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cy = H * cy_pct / 100
    if style == 'box':
        f = font(800 if italic else 700, size, italic)
        bg, fg = ((0, 0, 0, 255), (255, 255, 255, 255)) if dark else ((255, 255, 255, 255), (17, 17, 17, 255))
        lines = wrap(d, text, f, W - 180)
        lh, padx, r = size * 1.42, size * 0.5, size * 0.22
        y = cy - len(lines) * lh / 2
        for l in lines:
            w = d.textlength(l, font=f) + padx * 2
            d.rounded_rectangle([W / 2 - w / 2, y, W / 2 + w / 2, y + lh + 1], radius=r, fill=bg)
            d.text((W / 2, y + lh / 2 + 1), l, font=f, fill=fg, anchor='mm')
            y += lh
    elif style == 'shadow':  # clean look: no outline, soft drop shadow
        from PIL import ImageFilter
        f = font(800, size, italic)
        lines = wrap(d, text, f, max_w or W - 200)
        lh = size * 1.18
        sh_ = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ds = ImageDraw.Draw(sh_)
        y = cy - (len(lines) - 1) * lh / 2
        for l in lines:
            ds.text((W * cx_pct / 100, y + size * 0.06), l, font=f, fill=(0, 0, 0, 210), anchor='mm')
            d.text((W * cx_pct / 100, y), l, font=f, fill=tuple(color), anchor='mm')
            y += lh
        sh_ = sh_.filter(ImageFilter.GaussianBlur(max(2, size * 0.1)))
        img = Image.alpha_composite(sh_, img)
    else:
        f = font(800, size)
        lines = wrap(d, text, f, max_w or W - 200)
        lh = size * 1.18
        y = cy - (len(lines) - 1) * lh / 2
        for l in lines:
            d.text((W * cx_pct / 100, y), l, font=f, fill=(255, 255, 255, 255), anchor='mm', stroke_width=max(2, round(size * 0.075)), stroke_fill=(0, 0, 0, 230))
            y += lh
    img.save(path)


ACC_DT = 0.05  # one reveal step (6 steps = 0.3s)


def accent_pngs(tmp, k, toks, size, cy_pct, safe=0.70):
    """One PNG sequence per word: blurred + faint -> sharp. Words sit at their final place in the whole phrase.
    Stays inside the safe zone (70% of the width, centred); long phrases go on two lines."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    fp = os.path.join(FONT_DIR, 'InstrumentSerif-Italic.ttf')
    d = ImageDraw.Draw(Image.new('RGBA', (8, 8)))
    maxw = W * safe

    def layout(sz):
        f = ImageFont.truetype(fp, sz); sp = d.textlength(' ', font=f); ws = [d.textlength(t, font=f) for t in toks]
        lines = [list(range(len(toks)))]
        if sum(ws) + sp * (len(toks) - 1) > maxw and len(toks) > 1:  # split into two balanced lines
            best = min(range(1, len(toks)), key=lambda c: max(sum(ws[:c]) + sp * (c - 1), sum(ws[c:]) + sp * (len(toks) - c - 1)))
            lines = [list(range(best)), list(range(best, len(toks)))]
        widest = max(sum(ws[i] for i in ln) + sp * (len(ln) - 1) for ln in lines)
        return f, sp, ws, lines, widest
    f, sp, ws, lines, widest = layout(size)
    while widest > maxw and size > 70:
        size -= 6; f, sp, ws, lines, widest = layout(size)
    lh = size * 1.05
    pos = {}
    for li, ln in enumerate(lines):
        lw = sum(ws[i] for i in ln) + sp * (len(ln) - 1)
        x = W / 2 - lw / 2; y = H * cy_pct / 100 + (li - (len(lines) - 1) / 2) * lh
        for i in ln:
            pos[i] = (x, y); x += ws[i] + sp
    steps = [(16, 0.15), (11, 0.35), (7, 0.55), (4, 0.75), (2, 0.9), (0, 1.0)]
    out = []
    for j, t in enumerate(toks):
        x, y = pos[j]
        base = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(base).text((x, y), t, font=f, fill=(255, 255, 255, 255), anchor='lm')
        shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(shadow).text((x, y + size * 0.04), t, font=f, fill=(0, 0, 0, 150), anchor='lm')
        word = Image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(max(3, size * 0.06))), base)
        seq = []
        for st, (blur, alpha) in enumerate(steps):
            im = word.filter(ImageFilter.GaussianBlur(blur)) if blur else word.copy()
            im.putalpha(im.getchannel('A').point(lambda v, al=alpha: int(v * al)))
            pp = os.path.join(tmp, f'ac{k:02d}_{j:02d}_{st}.png'); im.save(pp); seq.append((pp, alpha))
        out.append(seq)
    return out


def tick_wav(path, n_letters, amp=0.03):
    """A few soft key ticks, like a word being typed. Very quiet."""
    import numpy as np, wave
    SR = 48000; n = min(5, max(2, n_letters // 2)); gap = 0.05
    out = np.zeros((int((n * gap + 0.05) * SR), 2), np.float32); rng = np.random.default_rng(n_letters)
    for j in range(n):
        m = int(0.02 * SR); s0 = int(j * gap * SR); t = np.arange(m) / SR
        x = rng.standard_normal(m).astype(np.float32); x = x - np.convolve(x, np.ones(4) / 4, mode='same')
        y = (x * 0.55 + np.sin(2 * np.pi * (2200 + 150 * j) * t) * 0.45) * np.exp(-t / 0.0035)
        y = y * amp * (0.8 + 0.4 * ((j * 37) % 5) / 5) / (np.abs(y).max() + 1e-6)
        out[s0:s0 + m, 0] += y; out[s0:s0 + m, 1] += y * 0.9
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes((np.clip(out, -1, 1) * 32767).astype(np.int16).tobytes())


def image_png(it, path):
    """Download the Drive image and place it on a transparent 1080x1920 frame, rounded with a soft shadow."""
    from PIL import Image, ImageDraw, ImageFilter
    src = os.path.join(ROOT, it['file']) if it.get('file') else os.path.join(WORK, f"dl-{it['drive']}")
    if not os.path.exists(src):
        import gdown
        gdown.download(id=it['drive'], output=src, quiet=True)
    im = Image.open(src).convert('RGBA')
    if it.get('full'):
        im.resize((W, H)).save(path); return
    w = int(W * float(it.get('w', 80)) / 100); h = int(w * im.height / im.width)
    im = im.resize((w, h), Image.LANCZOS)
    x, y = int(W * float(it.get('x', 50)) / 100 - w / 2), int(H * float(it.get('y', 45)) / 100 - h / 2)
    if it.get('raw'):  # cut-out graphic: place as is, keep its own alpha
        frame = Image.new('RGBA', (W, H), (0, 0, 0, 0)); frame.alpha_composite(im, (max(x, 0), max(y, 0))); frame.save(path); return
    if it.get('r', 28) == 0:  # square corners, no shadow (reference look)
        frame = Image.new('RGBA', (W, H), (0, 0, 0, 0)); frame.paste(im, (x, y)); frame.save(path); return
    mask = Image.new('L', (w, h), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=int(it.get('r', 28)), fill=255)
    frame = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); shadow.paste((0, 0, 0, 90), (x, y + 10), mask)
    frame = Image.alpha_composite(frame, shadow.filter(ImageFilter.GaussianBlur(18)))
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0)); layer.paste(im, (x, y), mask)
    Image.alpha_composite(frame, layer).save(path)


def crop_png(path):
    """Shrink a full-frame transparent PNG to its visible box (keeps ffmpeg memory low). Returns its x, y offset."""
    from PIL import Image
    im = Image.open(path)
    bb = im.getchannel('A').getbbox() if im.mode == 'RGBA' else None
    if not bb:
        return 0, 0
    x0, y0, x1, y1 = bb
    x0, y0 = x0 - x0 % 2, y0 - y0 % 2
    im.crop((x0, y0, x1, y1)).save(path)
    return x0, y0


LAST_EDGE_REPORT = {}


RECOVERED = []
CLAMPED = []
ACC_TICKS = []
ACC_SKIPPED = []


def recover_missed(words, audio, sr=16000, min_gap=0.5):
    """Where there's sound between two kept words, re-listen with Whisper: real words are added back
    (kept + captioned), noise (camera handling, breaths) stays out."""
    import numpy as np
    from faster_whisper import WhisperModel
    if 'asr' not in _models:
        _models['asr'] = WhisperModel(os.environ.get('WHISPER', 'small.en'), device='cpu', compute_type='int8')
    hop = sr // 100; n = len(audio) // hop
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-5)
    kept_idx = [i for i, w in enumerate(words) if not w.get('cut')]
    idx = [int(t * 100) for i in kept_idx for t in np.arange(words[i]['s'], words[i]['e'], 0.05) if int(t * 100) < n]
    speech = float(np.median(db[idx])) if idx else -25.0
    thr = max(float(np.percentile(db, 10)) + 8, speech - 22)
    junk = re.compile(r'^(thank you|thanks for watching|you|bye|okay|oh|uh|um|hmm|mm)[.!?,]*$', re.I)
    added = []
    RECOVERED.clear()
    for x in range(len(kept_idx) - 1):
        i, j = kept_idx[x], kept_idx[x + 1]
        if j != i + 1:
            continue  # cut words in between: that was a deliberate cut
        a, b = words[i]['e'] + 0.04, words[j]['s'] - 0.04
        if b - a < min_gap:
            continue
        v = db[int(a * 100):int(b * 100)] > thr
        if v.sum() < 25:  # under 0.25 s of sound: nothing to recover
            continue
        clip = audio[int(max(0, a - 0.3) * sr):int((b + 0.3) * sr)]
        segs, _ = _models['asr'].transcribe(clip, language='en', vad_filter=False, condition_on_previous_text=False, beam_size=5, word_timestamps=True)
        got = []
        for sg in segs:
            if sg.no_speech_prob > 0.6 or sg.avg_logprob < -1.0 or junk.match(sg.text.strip()):
                continue
            for wd in (sg.words or []):
                ws, we = max(0, a - 0.3) + wd.start, max(0, a - 0.3) + wd.end
                if wd.probability < 0.4 or ws < a - 0.05 or we > b + 0.05 or not wd.word.strip():
                    continue
                got.append(({'t': wd.word.strip(), 's': round(ws, 3), 'e': round(we, 3)}, wd.probability))
        if len(got) >= 2 and sum(p_ for _, p_ in got) / len(got) >= 0.6:
            for w_, _ in got:
                added.append(w_); RECOVERED.append([w_['s'], w_['t']])
    return sorted(words + added, key=lambda w: w['s'])


def refine_segs(segs, words, audio, sr=16000, tail=0.45, head=0.2):
    """Stretch each kept segment to where the voice actually stops/starts, so words aren't clipped.
    Never reaches into cut words or the next segment."""
    import numpy as np
    hop = sr // 100  # 10 ms
    n = len(audio) // hop
    if n == 0:
        return segs
    db = 20 * np.log10(np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-5)
    kept = [w for w in words if not w.get('cut')]
    idx = [int(t * 100) for w in kept for t in np.arange(w['s'], w['e'], 0.05)]
    idx = [i for i in idx if i < n]
    speech = float(np.median(db[idx])) if idx else float(np.percentile(db, 70))
    thr = max(float(np.percentile(db, 10)) + 8, speech - 22)
    cut_spans = [(w['s'], w['e']) for w in words if w.get('cut')]
    out = []
    for k, (a, b) in enumerate(segs):
        nxt = segs[k + 1][0] if k + 1 < len(segs) else len(audio) / sr + 0.04
        lim_b = min(b + (tail if k + 1 < len(segs) else 1.5), nxt - 0.04)
        for cs, ce in cut_spans:
            if cs >= b - 0.05:
                lim_b = min(lim_b, cs - 0.02)
        t = b
        while t + 0.01 <= lim_b and db[min(n - 1, int(t * 100))] > thr:
            t += 0.01
        b2 = max(b, min(lim_b, t + 0.06))
        prv = out[-1][1] if out else 0.0
        lim_a = max(a - head, prv + 0.04)
        for cs, ce in cut_spans:
            if ce <= a + 0.05:
                lim_a = max(lim_a, ce + 0.02)
        t = a
        while t - 0.01 >= lim_a and db[max(0, int((t - 0.01) * 100))] > thr:
            t -= 0.01
        a2 = min(a, max(lim_a, t - 0.03))
        out.append((a2, b2))
    loud = [round(b, 2) for a, b in out[:-1] if db[min(n - 1, int(b * 100))] > thr]
    LAST_EDGE_REPORT.clear(); LAST_EDGE_REPORT.update({'cuts': len(out) - 1, 'cuts_on_voice': len(loud), 'at_src': loud[:10], 'thr_db': round(thr, 1)})
    return out


# ---------- render ----------
def lift_filter(kf, s0, i, T=260):
    """moves the picture down by a changing amount (source seconds -> px) and fills the top by stretching the wall, so the head stays under the title"""
    k = [(float(t) - s0, float(v)) for t, v in kf]
    ex = f'{k[-1][1]:.1f}'
    for (ta, va), (tb, vb) in reversed(list(zip(k, k[1:]))):
        ex = f'if(lt(t,{tb:.3f}),{va:.1f}+({vb - va:.1f})*(t-({ta:.3f}))/{max(tb - ta, 0.01):.3f},{ex})'
    ex = f'if(lt(t,{k[0][0]:.3f}),{k[0][1]:.1f},{ex})'
    return [f'[p{i}]split=2[la{i}][lb{i}]', f'[la{i}]crop={W}:160:0:0,scale={W}:{160 + T},setsar=1[lc{i}]', f'[lb{i}]crop={W}:{H - 160}:0:160,setsar=1[ld{i}]',
            f"[lc{i}][ld{i}]vstack=2,crop={W}:{H}:0:'{T}-({ex})',setsar=1[v{i}]"]


def render(job, src, outdir):
    global W, H, FPS, FONT_JOB
    FONT_JOB = job.get('font')
    import fx
    W, H = (1920, 1080) if job.get('landscape') else (1080, 1920)
    fx.W, fx.H = W, H
    FPS = int(job.get('fps', 30)); fx.FPS = FPS  # 60 for clips filmed at 60
    fr = job.get('frame')  # layout editor: {"x","y","scale"} = top-left and zoom of the 1080x1920 picture
    reframe = ''
    if fr:
        sw, shh = round(W * fr['scale'] / 2) * 2, round(H * fr['scale'] / 2) * 2
        ox, oy = min(max(-int(fr['x']), 0), sw - W), min(max(-int(fr['y']), 0), shh - H)
        reframe = f'scale={sw}:{shh},crop={W}:{H}:{ox}:{oy},'
    info = probe(src)
    dur = float(info['format']['duration'])
    has_audio = any(s['codec_type'] == 'audio' for s in info['streams'])
    words = job['words']
    CLAMPED.clear()
    if job.get('clamp_long', True):  # a word "lasting" seconds usually hides a silence after it
        for i, w in enumerate(words):
            if w.get('cut') or not w['t'].strip():
                continue
            maxd = 0.3 + 0.085 * len(re.sub(r'[^A-Za-z0-9]', '', w['t']))
            if w['e'] - w['s'] > maxd + 0.5:
                CLAMPED.append([i, w['t'], w['s'], w['e']]); w['e'] = round(w['s'] + maxd, 3)
    segs = keep_segments(words, dur, float(job.get('gap', 0.2)), float(job.get('pad_in', 0.06)), float(job.get('pad_out', 0.12)))
    if has_audio and job.get('cut_mode', 'natural') == 'natural':
        # natural cutting: keep each sentence's ending + ~0.5s, keep short pauses, trim only dead air
        import cutter
        cutter.CUT_TAIL = float(job.get('cut_tail', 0.35))
        audio16 = load_wav16(src, 'refine.wav')
        if job.get('recover', False):  # off: it re-added a mistaken retake; re-listen gaps by hand instead
            words = recover_missed(words, audio16)
            job['words'] = words
        wav48 = os.path.join(WORK, 'nat.wav'); cutter.decode_wav(src, wav48)
        db = cutter.energy(wav48); os.remove(wav48)
        cutset = {i for i, w in enumerate(words) if w.get('cut')}
        voice = cutter.Voice(db, words, [i for i in range(len(words)) if i not in cutset])
        segs, _ = cutter.build_segs(words, cutset, voice, dur, 0.0, (), float(job.get('sent_pause', 0.6)), float(job.get('mid_pause', 0.6)), bool(job.get('missed_speech', False)), float(job.get('keep_upto', 1.15)))
        segs = refine_segs(segs, words, audio16, tail=float(job.get('tail', 0.8)), head=0.25)
        segs = [[round(a, 4), round(b, 4)] for a, b in segs]
        # never keep a piece with no kept (transcribed) words in it: that's untranscribed speech, usually a mistaken take
        kw = [w for i, w in enumerate(words) if i not in cutset and not w.get('cut')]
        segs = [sg for sg in segs if any(w['e'] > sg[0] and w['s'] < sg[1] for w in kw)]
    elif has_audio and job.get('refine', True):
        segs = refine_segs(segs, words, load_wav16(src, 'refine.wav'))
    out_dur = round(sum(e - s for s, e in segs), 4)

    tmp = os.path.join(WORK, 'png'); os.makedirs(tmp, exist_ok=True)
    for p in glob.glob(os.path.join(tmp, '*.png')):
        os.remove(p)
    overlays, cap_list = [], []
    hook = job.get('hook') or {}
    if (hook.get('text') or '').strip():
        p = os.path.join(tmp, 'hook.png')
        text_png(p, hook['text'].strip(), hook.get('style', 'box'), int(hook.get('size', 58)), float(hook.get('y', 14)), hook.get('bg') == 'black', bool(hook.get('italic')))
        secs = float(hook.get('secs', 0) or 0)
        overlays.append((p, 0, secs if secs > 0 else out_dur + 1, crop_png(p)))
    for k, tx in enumerate(job.get('texts') or []):  # fixed text between two source times, e.g. a title under the hook pictures
        from PIL import Image as _I, ImageDraw as _D
        keep_font, FONT_JOB = FONT_JOB, tx.get('font') or FONT_JOB
        sz, mw = int(tx.get('size', 48)), int(tx.get('maxw', 850)); dd = _D.Draw(_I.new('RGBA', (8, 8)))
        while sz > 24 and max(dd.textlength(l, font=font(800, sz)) for l in tx['text'].split('\n')) > mw:
            sz -= 1
        p = os.path.join(tmp, f'tx{k:02d}.png')
        text_png(p, tx['text'], tx.get('style', 'plain'), sz, float(tx['y']), max_w=mw + 20)
        FONT_JOB = keep_font
        overlays.append((p, src_to_out(float(tx['s']), segs), src_to_out(float(tx['e']), segs), crop_png(p)))
    cap = job.get('cap') or {}
    style = cap.get('style', 'plain')
    # emphasis words: big coloured text that replaces the captions while it shows
    emph_iv = []
    for k, em in enumerate(job.get('emph') or []):
        a = src_to_out(words[int(em['w'])]['s'], segs) + float(em.get('off', 0))
        b = src_to_out(words[int(em.get('we', em['w']))]['e'], segs) + float(em.get('hold', 0.35))
        p = os.path.join(tmp, f'em{k:03d}.png')
        col = em.get('color', '#FFFFFF').lstrip('#'); col = tuple(int(col[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
        text_png(p, em['text'], 'shadow', int(em.get('size', 120)), float(em.get('y', cap.get('y', 72))), italic=bool(em.get('italic')), color=col)
        overlays.append((p, a, b, crop_png(p))); emph_iv.append((a, b))
    # accent phrases: elegant serif italic, each word fades in from a blur as it's said (like "3 things").
    # Only where there's room: it stays at least ~1s and leaves before the next words start.
    ACC_TICKS.clear(); ACC_SKIPPED.clear()
    kept_idx = [i for i, w in enumerate(words) if not w.get('cut') and w['t'].strip()]
    for k, ac in enumerate(job.get('accent') or []):
        toks = ac['text'].split()
        wi = [int(x) for x in ac['ws']] if ac.get('ws') else [int(ac['w']) + j for j in range(len(toks))]
        times = [src_to_out(words[min(i, len(words) - 1)]['s'], segs) for i in wi]
        last = int(ac.get('we', wi[-1]))
        nxt = next((i for i in kept_idx if i > last), None)
        nxt_t = src_to_out(words[nxt]['s'], segs) if nxt is not None else out_dur
        end = min(nxt_t - 0.05, max(src_to_out(words[last]['e'], segs) + 0.6, times[0] + 1.4), times[0] + 2.4)
        if end - times[0] < float(ac.get('min_show', 1.0)):
            ACC_SKIPPED.append(ac['text']); continue
        for j, (png, t0) in enumerate(zip(accent_pngs(tmp, k, toks, int(ac.get('size', 140)), float(ac.get('y', 66))), times)):
            for st, (pp, alpha) in enumerate(png):
                a_ = t0 + st * ACC_DT
                b_ = end if st == len(png) - 1 else a_ + ACC_DT - 0.001
                overlays.append((pp, a_, b_, crop_png(pp)))
            ACC_TICKS.append((t0, len(re.sub(r'[^A-Za-z0-9]', '', toks[j]))))
        emph_iv.append((times[0], end))
    if style != 'none':
        acc_idx = {int(i) for ac in (job.get('accent') or []) if ac['text'] not in ACC_SKIPPED for i in (ac.get('ws') or [ac['w']])}
        G = caption_groups([dict(w, t='') if i in acc_idx else w for i, w in enumerate(words)], int(cap.get('n', 3)))  # accent words aren't captioned twice
        for i, g in enumerate(G):
            if any(x <= g['s'] < y for x, y in cap.get('hide') or []):  # source seconds without captions (a list is on screen instead)
                continue
            a = src_to_out(g['s'], segs)
            nxt = src_to_out(G[i + 1]['s'], segs) if i + 1 < len(G) else out_dur
            b = min(nxt, src_to_out(g['e'], segs) + 0.25)
            for ea, eb in emph_iv:
                if ea <= a < eb:
                    a = eb
                if a < ea < b:
                    b = ea
            if b - a < 0.05:
                continue
            p = os.path.join(tmp, f'c{i:04d}.png')
            cy = next((float(yy) for ya, yb, yy in cap.get('yat') or [] if ya <= g['s'] < yb), float(cap.get('y', 72)))  # caption height for some source seconds
            text_png(p, g['text'], style if style in ('box', 'shadow') else 'plain', int(cap.get('size', 52)), cy, cx_pct=float(cap.get('x', 50)), max_w=int(cap['maxw']) if cap.get('maxw') else None)
            overlays.append((p, a, b, crop_png(p))); cap_list.append({'text': g['text'], 'a': round(a, 3), 'b': round(b, 3)})

    # image overlays: full-frame transparent PNGs so they can slide
    imgs = []
    for k, it in enumerate(job.get('items') or []):
        if it.get('type', 'image') != 'image' or not (it.get('drive') or it.get('file')):
            continue
        a, b = src_to_out(float(it['s']), segs), src_to_out(float(it['e']), segs)
        if it.get('anim') == 'pop':  # grows in place with a small overshoot (about 0.27s)
            for j, sc in enumerate([0.35, 0.62, 0.86, 1.06, 1.14, 1.1, 1.04, 1.0]):
                p = os.path.join(tmp, f'img{k:03d}p{j}.png')
                image_png(dict(it, w=float(it.get('w', 80)) * sc), p)
                imgs.append((p, a + j / 30, a + (j + 1) / 30 - 0.001, 'fade', (0, 0), crop_png(p)))
            if b > a + 8 / 30 + 0.05:  # then hold at full size until its end time (was missing: items vanished after the pop)
                p = os.path.join(tmp, f'img{k:03d}h.png')
                image_png(it, p)
                imgs.append((p, a + 8 / 30, b, 'none', (0, 0), crop_png(p)))
            continue
        if b - a < 0.2:
            continue
        p = os.path.join(tmp, f'img{k:03d}.png')
        image_png(it, p)
        dxy = ((float(it.get('fx', it.get('x', 50))) - float(it.get('x', 50))) * W / 100, (float(it.get('fy', it.get('y', 45))) - float(it.get('y', 45))) * H / 100)
        imgs.append((p, a, b, it.get('anim', 'fade'), dxy, crop_png(p)))

    import fx
    brolls = fx.prep_broll(job, words, segs, src_to_out, out_dur)
    SFX_AUTO.clear()
    if has_audio and job.get('sfx_auto'):  # Openverse + earshot sound design (sfxauto.py)
        import sfxauto
        entries, rep = sfxauto.plan(job, words, segs, src_to_out, out_dur, outdir)
        job['sfx'] = list(job.get('sfx') or []) + entries
        SFX_AUTO.update(rep)
    sfxs = fx.prep_sfx(job, words, segs, src_to_out, out_dur) if has_audio else []
    if has_audio and job.get('accent_ticks', True):
        for k, (t0, nl) in enumerate(ACC_TICKS):
            wp = os.path.join(WORK, f'tick{k:02d}.wav'); tick_wav(wp, nl, float(job.get('tick_amp', 0.06)))
            sfxs.append({'wav': wp, 't': round(t0, 3), 'name': 'type'})
    zooms = fx.seg_zooms(job, segs)

    # every kept piece is its own input, trimmed on its own, so sound and picture can't drift apart
    cmd = ['ffmpeg', '-y', '-v', 'error', '-stats']
    for s, e in segs:
        cmd += ['-ss', f'{s:.4f}', '-t', f'{e - s + 0.2:.4f}', '-i', src]
    for p, a, b, an, _, _o in imgs:
        cmd += ['-i', p]  # single still frame: overlay repeats it, nothing is buffered
    for p, a, b, _o in overlays:
        cmd += ['-i', p]
    for br in brolls:
        cmd += br['input']
    for sx in sfxs:
        cmd += ['-i', sx['wav']]
    fc, cat = [], ''
    for i, (s, e) in enumerate(segs):
        d = e - s
        fc.append(f"[{i}:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}," + reframe + fx.zoom_filter(zooms[i], d, W, H) + f"setsar=1,trim=duration={d:.4f},setpts=PTS-STARTPTS[{'p' if job.get('lift') else 'v'}{i}]")
        if job.get('lift'):
            fc += lift_filter(job['lift'], s, i)
        if has_audio:
            fc.append(f"[{i}:a]aresample=48000,atrim=duration={d:.4f},asetpts=PTS-STARTPTS,afade=t=in:d=0.008,afade=t=out:st={max(0, d - 0.012):.4f}:d=0.012[a{i}]")
            cat += f'[v{i}][a{i}]'
        else:
            cat += f'[v{i}]'
    fc.append(f"{cat}concat=n={len(segs)}:v=1:a={1 if has_audio else 0}[vc]" + ('[aout]' if has_audio else ''))
    last, base = 'vc', len(segs)
    if job.get('grade'):  # e.g. dark night footage: eq=brightness=0.05:gamma=1.25
        fc.append(f"[vc]{job['grade']},setsar=1[vg]"); last = 'vg'
    for k, bw in enumerate(job.get('bw') or []):  # black-and-white moments (output time from words)
        ba = src_to_out(words[int(bw['w'])]['s'], segs) - 0.05
        bb = src_to_out(words[int(bw['we'])]['e'], segs) + float(bw.get('hold', 0.2))
        fc.append(f"[{last}]hue=s=0:enable='between(t,{ba:.3f},{bb:.3f})'[bw{k}]"); last = f'bw{k}'
    bbase = len(segs) + len(imgs) + len(overlays)
    for k, br in enumerate(brolls):  # b-roll goes under images, captions and hook
        fc.append(f"[{bbase + k}:v]" + br['chain'] + f"[br{k}]")
        fc.append(f"[{last}][br{k}]overlay=0:0:eof_action=pass:enable='between(t,{br['a']:.3f},{br['b']:.3f})'[bb{k}]")
        last = f'bb{k}'
    for k, (p, a, b, an, dxy, (ox, oy)) in enumerate(imgs):
        d = b - a
        fc.append(f"[{base + k}:v]format=rgba[im{k}]")
        x = '0'
        y = f"if(lt(t,{a:.3f}+0.3),pow(1-(t-{a:.3f})/0.3,3)*90,0)" if an == 'slide' else '0'
        if an == 'fly':
            e = f"pow(1-(t-{a:.3f})/0.45,3)"
            x = f"if(lt(t,{a:.3f}+0.45),{dxy[0]:.1f}*{e},0)"
            y = f"if(lt(t,{a:.3f}+0.45),{dxy[1]:.1f}*{e},0)"
        fc.append(f"[{last}][im{k}]overlay=x='{ox}+{x}':y='{oy}+{y}':eval=frame:enable='between(t,{a:.3f},{b:.3f})'[ii{k}]")
        last = f'ii{k}'
    base += len(imgs)
    for k, (p, a, b, (ox, oy)) in enumerate(overlays):
        fc.append(f"[{last}][{base + k}:v]overlay={ox}:{oy}:enable='between(t,{a:.3f},{b:.3f})'[o{k}]")
        last = f'o{k}'
    fc.append(f'[{last}]setsar=1,split=2[vf][vp0]')
    fc.append(f'[vp0]scale={W // 2}:{H // 2}[vp]')
    if has_audio:
        sbase = len(segs) + len(imgs) + len(overlays) + len(brolls)
        if sfxs:
            fc.append('[aout]aformat=sample_rates=48000:channel_layouts=stereo[voice]')
            mix = '[voice]'
            for k, sx in enumerate(sfxs):
                ms = int(sx['t'] * 1000)
                fc.append(f"[{sbase + k}:a]aformat=sample_rates=48000:channel_layouts=stereo,adelay={ms}|{ms}[sx{k}]")
                mix += f'[sx{k}]'
            fc.append(f"{mix}amix=inputs={len(sfxs) + 1}:duration=first:normalize=0:dropout_transition=0,alimiter=limit=0.95[amx]")
            fc.append('[amx]asplit=2[af][ap]')
        else:
            fc.append('[aout]asplit=2[af][ap]')
    script = os.path.join(WORK, 'filter.txt')
    open(script, 'w').write(';\n'.join(fc))
    final, preview = os.path.join(outdir, 'final.mp4'), os.path.join(outdir, 'preview.mp4')
    cmd += ['-filter_complex_script', script]
    cmd += ['-map', '[vf]'] + (['-map', '[af]', '-c:a', 'aac', '-b:a', job.get('abr', '160k')] if has_audio else [])
    cmd += ['-c:v', 'libx264', '-preset', job.get('preset', 'veryfast'), '-crf', str(job.get('crf', 26)), '-maxrate', job.get('maxrate', '3M'), '-bufsize', job.get('bufsize', '6M'), '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', final]
    cmd += ['-map', '[vp]'] + (['-map', '[ap]', '-c:a', 'aac', '-b:a', '96k'] if has_audio else [])
    cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', preview]
    sh(cmd)
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', f'fps=1/{max(out_dur / 8, 0.5):.3f},scale={W // 4}:{H // 4},tile=8x1', '-frames:v', '1', os.path.join(outdir, 'sheet.jpg')])
    if job.get('check_every'):  # small frames of the finished file, start to end, plus full-size ones
        n = int(out_dur / float(job['check_every'])) + 1
        sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', f"fps=1/{float(job['check_every'])}:start_time=0:round=down,scale=300:-2,tile=8x{-(-n // 8)}", '-frames:v', '1', '-q:v', '4', os.path.join(outdir, 'frames.jpg')])
        for k, t in enumerate(job.get('check_at') or []):
            sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t if t >= 0 else out_dur + t), '-i', final, '-frames:v', '1', '-q:v', '3', os.path.join(outdir, f'full{k}.jpg')])
    json.dump({'segments': segs, 'captions': cap_list, 'out_dur': out_dur,
               'broll': [{k: v for k, v in br.items() if k in ('name', 'a', 'b')} for br in brolls],
               'sfx': [{k: v for k, v in sx.items() if k in ('name', 't')} for sx in sfxs], 'zooms': zooms},
              open(os.path.join(outdir, 'timeline.json'), 'w'))
    return {'raw_s': round(dur, 2), 'final_s': out_dur, 'pieces': len(segs), 'captions': len(cap_list), 'broll': len(brolls), 'sfx': len(sfxs),
            'final_mb': round(os.path.getsize(final) / 1048576, 1), 'preview_mb': round(os.path.getsize(preview) / 1048576, 1)}, segs


def listen(final, outdir, words, segs):
    """Gemini hears the finished reel (same strict prompt as the long-form audit) and lists leftover retakes, restarts and cut-off sentences."""
    import base64, requests, course
    mp3 = os.path.join(WORK, 'listen.mp3')
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vn', '-ac', '1', '-ar', '24000', '-b:a', '64k', mp3])
    d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', mp3], capture_output=True, text=True).stdout.strip() or 0)
    b64 = base64.b64encode(open(mp3, 'rb').read()).decode()
    prompt = course.AUDIT.replace('{t0:.0f}', '0').replace('{d:.0f}', f'{d:.0f}') + '\nThe video ends where the audio ends: also flag it if the very last sentence is chopped.'
    res, used = None, None
    for model in course.gemini_models()[:4]:
        for attempt in range(3):
            try:
                r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': os.environ['GEMINI_API_KEY']}, timeout=600,
                                  json={'contents': [{'parts': [{'inline_data': {'mime_type': 'audio/mp3', 'data': b64}}, {'text': prompt}]}],
                                        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1}})
                if r.status_code in (429, 503):
                    time.sleep(30); continue
                r.raise_for_status()
                res = json.loads(r.json()['candidates'][0]['content']['parts'][0]['text']); used = model
                break
            except Exception as e:
                print('listen failed', model, e, flush=True); time.sleep(5)
        if res is not None:
            break
    res = res or {'transcript': '', 'issues': [], 'failed': True}
    if isinstance(res, list):
        res = {'transcript': '', 'issues': res}
    kept = [[i, w['t'], round(src_to_out(w['s'], segs), 2)] for i, w in enumerate(words) if not w.get('cut') and w['t'].strip()]
    json.dump(dict(res, model=used, dur=round(d, 2), kept_words=kept), open(os.path.join(outdir, 'listen.json'), 'w'))
    return {'issues': len(res.get('issues', [])), 'model': used, 'failed': bool(res.get('failed'))}


def check(final, words, segs, verify=True):
    """Measure the result: leftover silences, and how far captions sit from the spoken words."""
    shape = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height,sample_aspect_ratio', '-of', 'csv=p=0', final], capture_output=True, text=True).stdout.strip()
    if shape.rstrip(',') not in (f'{W},{H},1:1', f'{W},{H},N/A'):  # a wrong pixel shape plays stretched (26 Dec 2026)
        raise RuntimeError(f'stretched video: {shape}')
    r = subprocess.run(['ffmpeg', '-v', 'info', '-i', final, '-af', 'silencedetect=noise=-35dB:d=0.35', '-f', 'null', '-'], capture_output=True, text=True)
    sil = [float(x) for x in re.findall(r'silence_duration: ([\d.]+)', r.stderr)]
    if not verify:  # quick check only: re-transcribing the result takes minutes
        return {'silences_over_0.35s': len(sil), 'longest_silence_s': round(max(sil), 2) if sil else 0}
    heard = words_from_audio(load_wav16(final, 'check16k.wav'))
    expect = [w for w in words if not w.get('cut') and w['t'].strip()]
    norm = lambda t: re.sub(r'[^a-z0-9]', '', t.lower())
    sm = difflib.SequenceMatcher(a=[norm(w['t']) for w in expect], b=[norm(w['t']) for w in heard], autojunk=False)
    diffs = []
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            diffs.append(abs(src_to_out(expect[a + k]['s'], segs) - heard[b + k]['s']))
    diffs.sort()
    pct = lambda q: round(diffs[min(len(diffs) - 1, int(q * len(diffs)))], 3) if diffs else None
    return {'silences_over_0.35s': len(sil), 'longest_silence_s': round(max(sil), 2) if sil else 0,
            'words_matched': f'{len(diffs)}/{len(expect)}', 'caption_offset_median_s': pct(0.5), 'caption_offset_p90_s': pct(0.9), 'caption_offset_max_s': diffs[-1] if diffs else None}


def drive_upload(path, name, folder):
    """Send a finished file to Firdaws's Drive via his Apps Script web app (secret DRIVE_UPLOAD_URL)."""
    import base64, requests
    url = os.environ.get('DRIVE_UPLOAD_URL')
    if not url:
        raise RuntimeError('DRIVE_UPLOAD_URL secret is not set')
    if os.path.getsize(path) > 20 * 1048576:  # big files: resumable upload (the web app times out)
        from course import drive_put
        return drive_put(path, name, folder)
    data = base64.b64encode(open(path, 'rb').read())
    r = requests.post(url, params={'name': name, 'folder': folder}, data=data, headers={'Content-Type': 'text/plain'}, timeout=600)
    txt = r.text.strip()
    if r.status_code != 200 or not re.fullmatch(r'[\w-]{20,}', txt):
        raise RuntimeError(f'Drive upload failed ({r.status_code}): {txt[:300]}')
    return txt


def drive_move(fid, parent):
    """Move a Drive file/folder under `parent` (uses the Apps Script's Drive token)."""
    import requests
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120)
    tok = json.loads(r.text)['token']; h = {'Authorization': 'Bearer ' + tok}
    cur = requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'fields': 'parents'}, headers=h, timeout=60).json().get('parents', [])
    if parent in cur:
        return 'already there'
    r = requests.patch(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'addParents': parent, 'removeParents': ','.join(cur), 'fields': 'id,parents'}, headers=h, timeout=60)
    r.raise_for_status()
    return 'moved'


def drive_parent_of(fid):
    import requests
    r = requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120)
    tok = json.loads(r.text)['token']
    return requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}', params={'fields': 'parents'}, headers={'Authorization': 'Bearer ' + tok}, timeout=60).json()['parents'][0]


def main(job_path):
    job_id = os.path.splitext(os.path.basename(job_path))[0]
    job = json.load(open(job_path))
    outdir = os.path.join(OUT, job_id); os.makedirs(outdir, exist_ok=True)
    status = {'job': job_id, 'step': job.get('step'), 'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        if job.get('step') == 'move':
            status['moves'] = []
            for m in job.get('moves', []):
                fid = drive_parent_of(m['parent_of']) if m.get('parent_of') else m['id']
                status['moves'].append({'id': fid, 'result': drive_move(fid, m['to'])})
                if m.get('name'):  # rename too
                    from course import drive_token
                    import requests
                    status['moves'][-1]['renamed'] = requests.patch(f'https://www.googleapis.com/drive/v3/files/{fid}', json={'name': m['name']}, headers={'Authorization': 'Bearer ' + drive_token('Unsorted')[0]}, timeout=60).status_code
            if job.get('trash'):
                import requests
                tok = json.loads(requests.post(os.environ['DRIVE_UPLOAD_URL'], params={'action': 'token', 'folder': 'Unsorted'}, data=b'', timeout=120).text)['token']
                status['trashed'] = [requests.patch(f'https://www.googleapis.com/drive/v3/files/{t}', json={'trashed': True},
                                                    headers={'Authorization': 'Bearer ' + tok}, timeout=60).status_code for t in job['trash']]
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'sheetcsv':  # read tabs of a Google Sheet as CSV (for swipe files too big for the connector)
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}
            got = {}
            for name in job['sheets']:
                r = requests.get(f"https://docs.google.com/spreadsheets/d/{job['id']}/gviz/tq", params={'tqx': 'out:csv', 'sheet': name}, headers=h, timeout=60)
                fn = re.sub(r'[^A-Za-z0-9]+', '_', name) + '.csv'
                open(os.path.join(outdir, fn), 'w').write(r.text if r.ok else '')
                got[name] = r.status_code
            status['sheets'] = got
            status['ok'] = all(c == 200 for c in got.values())
            raise StopIteration
        if job.get('step') == 'public':  # anyone with the link can view (so Buffer can fetch the file)
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}
            status['public'] = [requests.post(f'https://www.googleapis.com/drive/v3/files/{fid}/permissions', json={'type': 'anyone', 'role': 'reader'},
                                              headers=h, timeout=60).status_code for fid in job['ids']]
            status['ok'] = all(c == 200 for c in status['public'])
            raise StopIteration
        if job.get('step') == 'transfer':  # offer ownership of a folder tree to another Google account
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}; api = 'https://www.googleapis.com/drive/v3/files'
            items, todo = [], [job['folder']]
            while todo:
                fid = todo.pop()
                m = requests.get(f'{api}/{fid}', params={'fields': 'id,name,mimeType,size,ownedByMe'}, headers=h, timeout=60).json()
                items.append(m)
                if m.get('mimeType') == 'application/vnd.google-apps.folder':
                    tok_ = None
                    while True:
                        r = requests.get(api, params={'q': f"'{fid}' in parents and trashed=false", 'pageSize': 1000, 'pageToken': tok_,
                                                      'fields': 'nextPageToken,files(id,mimeType)'}, headers=h, timeout=60).json()
                        todo += [c['id'] for c in r.get('files', [])]
                        tok_ = r.get('nextPageToken')
                        if not tok_: break
            done = []
            for m in items:
                if not m.get('ownedByMe'):
                    done.append({'name': m.get('name'), 'result': 'not mine, skipped'}); continue
                r = requests.post(f"{api}/{m['id']}/permissions", params={'sendNotificationEmail': 'false', 'fields': 'id'},
                                  json={'type': 'user', 'role': 'writer', 'emailAddress': job['to']}, headers=h, timeout=60)
                if r.status_code != 200:
                    done.append({'name': m.get('name'), 'result': f'share failed {r.status_code}: {r.text[:150]}'}); continue
                r2 = requests.patch(f"{api}/{m['id']}/permissions/{r.json()['id']}", json={'role': 'writer', 'pendingOwner': True},
                                    headers=h, timeout=60)
                done.append({'name': m.get('name'), 'mb': round(int(m.get('size', 0)) / 1048576), 'result': 'offered' if r2.status_code == 200 else f'offer failed {r2.status_code}: {r2.text[:150]}'})
            status['items'] = done
            status['total_gb'] = round(sum(d.get('mb', 0) for d in done) / 1024, 2)
            status['ok'] = all(d['result'] in ('offered', 'not mine, skipped') for d in done)
            raise StopIteration
        if job.get('step') == 'fetchpage':  # fetch web pages + files the workspace can't reach (e.g. sound previews)
            import requests
            os.makedirs(outdir, exist_ok=True); status['saved'] = []
            for k, u in enumerate(job.get('pages', [])):
                t = requests.get(u, headers={'User-Agent': 'Mozilla/5.0'}, timeout=60).text
                open(os.path.join(outdir, f'page{k}.html'), 'w').write(t); status['saved'].append(f'page{k}.html')
            for f in job.get('files', []):
                r = requests.get(f['url'], headers={'User-Agent': 'Mozilla/5.0'}, timeout=120); r.raise_for_status()
                open(os.path.join(outdir, f['name']), 'wb').write(r.content); status['saved'].append(f['name'])
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'textreel':  # b-roll + one full-frame text overlay (text-on-b-roll reels)
            src = get_video(job['drive_id']); os.makedirs(outdir, exist_ok=True)
            a, b = float(job.get('s', 0)), float(job['e']); fr = job.get('frame', {'x': 0, 'y': 0, 'scale': 1})
            sw, shh = round(1080 * fr['scale'] / 2) * 2, round(1920 * fr['scale'] / 2) * 2
            ox, oy = min(max(-int(fr['x']), 0), sw - 1080), min(max(-int(fr['y']), 0), shh - 1920)
            vf = (f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,scale={sw}:{shh},crop=1080:1920:{ox}:{oy},"
                  f"eq=brightness={job.get('dim', -0.06)},fps=30,format=yuv420p[v];[v][1:v]overlay=0:0[o]")
            out = os.path.join(WORK, 'textreel.mp4')
            sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(a), '-t', str(b - a), '-i', src, '-i', os.path.join(ROOT, job['overlay']),
                '-filter_complex', vf, '-map', '[o]', '-an', '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-movflags', '+faststart', out])
            sh(['ffmpeg', '-y', '-v', 'error', '-ss', str((b - a) / 2), '-i', out, '-frames:v', '1', '-vf', 'scale=540:-2', os.path.join(outdir, 'peek.jpg')])
            status['drive'] = drive_upload(out, job['drive_name'], job.get('drive_folder', 'Unsorted'))
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'uploadout':  # send files already on the out branch to Drive (no re-render)
            subprocess.run(['git', 'fetch', '-q', 'origin', '+refs/heads/out:refs/remotes/origin/out'], cwd=ROOT, check=True)
            from course import drive_put
            status['drive'] = []
            for u in job['uploads']:
                os.makedirs(WORK, exist_ok=True); tmpf = os.path.join(WORK, u['path'].replace('/', '_'))
                with open(tmpf, 'wb') as fh:
                    subprocess.run(['git', 'show', 'origin/out:' + u['path']], cwd=ROOT, stdout=fh, check=True)
                status['drive'].append({'name': u['name'], 'id': drive_put(tmpf, u['name'], u.get('folder', 'Unsorted'))})
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'upload':
            status['drive'] = [{'name': u['name'], 'id': drive_upload(os.path.join(ROOT, u['file']), u['name'], u.get('folder', 'Unsorted'))} for u in job['uploads']]
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'move':  # move Drive files/folders into another folder (uses the Apps Script token)
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted'); h = {'Authorization': 'Bearer ' + tok}; done = []
            for fid in job['ids']:
                cur = requests.get(f'https://www.googleapis.com/drive/v3/files/{fid}?fields=parents&supportsAllDrives=true', headers=h, timeout=60).json()
                r = requests.patch(f"https://www.googleapis.com/drive/v3/files/{fid}?addParents={job['to']}&removeParents={','.join(cur.get('parents', []))}&supportsAllDrives=true", headers=h, timeout=60)
                done.append({'id': fid, 'status': r.status_code})
            status['moved'] = done; status['ok'] = all(d['status'] == 200 for d in done)
            raise StopIteration
        if job.get('step') == 'broll':
            import analyze
            analyze.broll(job, outdir, status)
            status['ok'] = True
            raise StopIteration
        if job.get('step') == 'ytcheck':  # which YouTube channel the saved consent belongs to
            import yt_upload
            status['channel'] = yt_upload.check()
            status['ok'] = True
            raise StopIteration
        os.makedirs(WORK, exist_ok=True)
        src = os.path.join(ROOT, job['file']) if job.get('file') else get_url(job['url']) if job.get('url') else join_videos(job['drive_ids']) if job.get('drive_ids') else get_video(job['drive_id'])
        info = probe(src)
        v = next(s for s in info['streams'] if s['codec_type'] == 'video')
        status['source'] = {'duration': round(float(info['format']['duration']), 2), 'codec': v.get('codec_name'), 'w': v.get('width'), 'h': v.get('height'), 'mb': round(os.path.getsize(src) / 1048576, 1),
                            'fps': v.get('avg_frame_rate'), 'pix': v.get('pix_fmt'), 'transfer': v.get('color_transfer'), 'sar': v.get('sample_aspect_ratio'), 'rot': [d.get('rotation') for d in v.get('side_data_list') or []], 'bitrate': v.get('bit_rate')}
        if job.get('step') == 'fetch':  # working copy for local study/tests
            import shutil
            if job.get('scale'):
                sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', f"scale={job['scale']}", '-c:v', 'libx264', '-preset', 'veryfast',
                    '-crf', str(job.get('crf', 26)), '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', os.path.join(outdir, 'work.mp4')])
            else:
                shutil.copy(src, os.path.join(outdir, 'work' + os.path.splitext(job.get('name', '.mp4'))[1]))
            status['ok'] = True
        elif job.get('step') == 'todrive':  # keep a copy of the source in Drive so later stages reuse it
            from course import drive_put
            status['drive'] = drive_put(src, job['drive_name'], job.get('drive_folder', 'Unsorted'))
            status['ok'] = True
        elif job.get('step') == 'segments':  # fast timestamped transcript for long videos (chapters, descriptions)
            from faster_whisper import WhisperModel
            m = WhisperModel(job.get('model', 'base.en'), device='cpu', compute_type='int8')
            segs, _ = m.transcribe(load_wav16(src, 'src16k.wav'), language='en', vad_filter=True, beam_size=1)
            lines = []
            for sg in segs:
                t = int(sg.start); lines.append(f"[{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}] {sg.text.strip()}")
            open(os.path.join(outdir, 'segments.txt'), 'w').write('\n'.join(lines))
            status['segments'] = len(lines)
        elif job.get('step') == 'youtube':  # upload straight from Drive to YouTube (no local internet needed)
            import yt_upload
            status['youtube'] = yt_upload.upload(src, job)
        elif job.get('step') == 'still':  # full-size frames at given times (layout mock-ups)
            status['stills'] = []
            for k, t in enumerate(job.get('times', [5])):
                o = os.path.join(outdir, f'still{k}.jpg')
                sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(t), '-i', src, '-frames:v', '1', '-q:v', '3', o])
                status['stills'].append(os.path.basename(o))
        elif job.get('step') == 'sheets':  # timestamped contact sheets of a long video (b-roll study): one frame every `every` s
            ev, per = float(job.get('every', 4)), int(job.get('per', 40))
            dur = float(info['format']['duration'])
            fdir = os.path.join(WORK, 'sheetframes'); os.makedirs(fdir, exist_ok=True)
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', f'fps=1/{ev},scale=300:-2', '-q:v', '5', os.path.join(fdir, 'f%05d.jpg')])
            from PIL import Image, ImageDraw, ImageFont
            fl = sorted(os.listdir(fdir)); fnt = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
            status['sheets'] = []
            for k in range(0, len(fl), per):
                ims = [Image.open(os.path.join(fdir, f)) for f in fl[k:k + per]]
                w, h = ims[0].size; cols = 8; rows = -(-len(ims) // cols)
                sheet = Image.new('RGB', (cols * w, rows * h))
                for j, im in enumerate(ims):
                    t = (k + j) * ev; x, y = (j % cols) * w, (j // cols) * h
                    sheet.paste(im, (x, y)); d = ImageDraw.Draw(sheet)
                    lab = f'{int(t // 60)}:{int(t % 60):02d}'
                    d.rectangle([x, y, x + 74, y + 28], fill=(0, 0, 0)); d.text((x + 5, y + 2), lab, font=fnt, fill=(255, 255, 0))
                name = f'sheet{k // per:02d}.jpg'; sheet.save(os.path.join(outdir, name), quality=70); status['sheets'].append(name)
            status['duration'] = dur
        elif job.get('step') == 'montage':
            font_f = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
            parts = []
            for k, c in enumerate(job['clips']):
                a, b = c['s'], c['e']; o = os.path.join(WORK, f'mt{k:03d}.mp4')
                lab = (f"{int(a // 60)}:{int(a % 60):02d}-{int(b // 60)}:{int(b % 60):02d}  " + c.get('label', '')).replace(':', '\\:').replace("'", '')
                sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(a), '-t', str(b - a), '-i', src, '-an',
                    '-vf', f"scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1,"
                           f"drawtext=fontfile={font_f}:text='{lab}':x=24:y=24:fontsize=34:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=10",
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', o])
                parts.append(o)
            lst = os.path.join(WORK, 'mt.txt'); open(lst, 'w').write(''.join(f"file '{q}'\n" for q in parts))
            out = os.path.join(WORK, 'montage.mp4')
            sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', out])
            status['mb'] = round(os.path.getsize(out) / 1048576, 1)
            from course import drive_put
            status['drive'] = drive_put(out, job['drive_name'], job.get('drive_folder', 'Unsorted'))
        elif job.get('step') == 'peek':  # listen closely to a few short ranges: raw Whisper words with confidence
            from faster_whisper import WhisperModel
            m = WhisperModel(job.get('model', 'medium.en'), device='cpu', compute_type='int8')
            audio = load_wav16(src, 'peek.wav'); status['peek'] = []
            for a, b in job['ranges']:
                part, _ = m.transcribe(audio[int(a * 16000):int(b * 16000)], language='en', word_timestamps=True, vad_filter=False,
                                       condition_on_previous_text=False, beam_size=5)
                status['peek'].append({'range': [a, b], 'words': [[round(a + wd.start, 2), round(a + wd.end, 2), wd.word.strip(), round(wd.probability, 2)]
                                                                 for sg in part for wd in (sg.words or [])]})
        elif job.get('step') == 'hear':  # listening check on a finished file (when the one inside render failed)
            status['listen'] = listen(src, outdir, [], [])
            status['ok'] = True
        elif job.get('step') == 'qa':  # listen to the first/last seconds of finished clips
            from faster_whisper import WhisperModel
            from reelref import get_file_cloud
            m = WhisperModel(job.get('model', 'medium.en'), device='cpu', compute_type='int8'); status['qa'] = []
            for f in job['files']:
                audio = load_wav16(get_file_cloud({'drive': f['id']}), f['id'] + '.wav'); d = len(audio) / 16000
                rec = {'name': f['name'], 'dur': round(d, 2)}
                for key, (a, b) in (('start', (0, 4)), ('end', (max(0, d - 4), d))):
                    part, _ = m.transcribe(audio[int(a * 16000):int(b * 16000)], language='en', word_timestamps=True, vad_filter=False,
                                           condition_on_previous_text=False, beam_size=5)
                    rec[key] = ' '.join(f"{wd.word.strip()}@{a + wd.start:.2f}-{a + wd.end:.2f}({wd.probability:.2f})" for sg in part for wd in (sg.words or []))
                status['qa'].append(rec)
        elif job.get('step') == 'words':  # word timings for a few ranges of a long video (clips), plus a frame per range
            audio = load_wav16(src, 'src16k.wav'); status['ranges'] = []
            for k, (a, b) in enumerate(job['ranges']):
                ws = words_from_audio(audio[int(a * 16000):int(b * 16000)])
                for w in ws:
                    w['s'] = round(w['s'] + a, 3); w['e'] = round(w['e'] + a, 3)
                status['ranges'].append({'range': [a, b], 'words': ws})
                sh(['ffmpeg', '-y', '-v', 'error', '-ss', str(a + 2), '-i', src, '-frames:v', '1', '-vf', 'scale=480:-2', os.path.join(outdir, f'f{k:02d}.jpg')])
            json.dump(status['ranges'], open(os.path.join(outdir, 'words.json'), 'w'))
            status['ranges'] = len(status['ranges'])
        elif job.get('step') == 'lowres':  # small full-length copy (keeps aspect) so a reference can be studied frame by frame
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', f"scale={int(job.get('w', 720))}:-2,fps={int(job.get('fps', 30))}",
                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(job.get('crf', 30)), '-c:a', 'aac', '-b:a', '96k',
                '-movflags', '+faststart', os.path.join(outdir, 'lowres.mp4')])
            status['mb'] = round(os.path.getsize(os.path.join(outdir, 'lowres.mp4')) / 1048576, 1)
        elif job.get('step') == 'transcribe':
            words = words_from_audio(load_wav16(src, 'src16k.wav'))
            json.dump(words, open(os.path.join(outdir, 'words.json'), 'w'))
            status['words'] = len(words)
            status['text'] = ' '.join(w['t'] for w in words)
            if job.get('sfx_study'):  # earshot listens to the reference: every sound event, tagged, synced to the cuts
                try:
                    from earshot import api
                    tl = api.timeline(src, video=src)
                    json.dump(tl, open(os.path.join(outdir, 'sfx_timeline.json'), 'w'), default=str, indent=1)
                    status['sfx_summary'] = tl.get('summary') if isinstance(tl, dict) else str(tl)[:3000]
                except Exception as e:
                    status['sfx_error'] = f'{type(e).__name__}: {e}'
            # small uncut copy for the timeline editor, sized to stay under ~18 MB
            dur = float(info['format']['duration'])
            vk = max(180, min(900, int(18 * 8 * 1024 / dur) - 64))
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', 'scale=540:960:force_original_aspect_ratio=increase,crop=540:960,fps=30',
                '-c:v', 'libx264', '-preset', 'veryfast', '-b:v', f'{vk}k', '-maxrate', f'{vk * 2}k', '-bufsize', f'{vk * 2}k', '-g', '30',
                '-c:a', 'aac', '-b:a', '64k', '-ac', '1', '-movflags', '+faststart', os.path.join(outdir, 'proxy.mp4')])
            status['proxy_mb'] = round(os.path.getsize(os.path.join(outdir, 'proxy.mp4')) / 1048576, 1)
            # contact sheet of evenly spaced frames, to study a reference's style cheaply
            n = int(job.get('frames', 0))
            if n:
                rows = -(-n // 8)
                sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vf', f'fps={n}/{dur:.3f},scale=220:-2,tile=8x{rows}',
                    '-frames:v', '1', '-q:v', '4', os.path.join(outdir, 'frames.jpg')])
        elif job.get('step') == 'speed':  # play a finished video faster (e.g. 1.1x) so a second version isn't a duplicate
            f = float(job.get('factor', 1.1))
            out = os.path.join(WORK, 'speed.mp4')
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-filter_complex', f'[0:v]setpts=PTS/{f}[v];[0:a]atempo={f}[a]',
                '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out])
            from course import drive_put
            status['drive'] = drive_put(out, job['drive_name'], job.get('drive_folder', 'Unsorted'))
            if job.get('drive_parent'):
                status['drive_move'] = drive_move(status['drive'], job['drive_parent'])
            if job.get('public'):
                import requests
                from course import drive_token
                tok, _ = drive_token('Unsorted')
                status['public'] = requests.post(f"https://www.googleapis.com/drive/v3/files/{status['drive']}/permissions", json={'type': 'anyone', 'role': 'reader'},
                                                 headers={'Authorization': 'Bearer ' + tok}, timeout=60).status_code
        elif job.get('step') == 'volume':  # change loudness only; video copied untouched
            import requests
            from course import drive_token
            tok, _ = drive_token('Unsorted')
            meta = requests.get(f"https://www.googleapis.com/drive/v3/files/{job['drive_id']}", params={'fields': 'name,parents'},
                                headers={'Authorization': 'Bearer ' + tok}, timeout=60).json()
            out = os.path.join(WORK, 'volume.mp4')  # big file: keep it out of the results branch
            vid = ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(job['crf'])] if job.get('crf') else ['-c:v', 'copy']  # crf = smaller file
            sh(['ffmpeg', '-y', '-v', 'error', '-i', src, *vid, '-af', f"volume={float(job.get('gain', 0.8))}",
                '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', out])
            status['mb'] = round(os.path.getsize(out) / 1048576)
            name = job.get('drive_name') or os.path.splitext(meta.get('name', 'video'))[0] + ' - quieter.mp4'
            from course import drive_put  # resumable: works for multi-GB files
            status['drive'] = drive_put(out, name, job.get('drive_folder', 'Unsorted'))
            dest = job.get('drive_parent') or (meta.get('parents') or [None])[0]  # chosen folder, else next to the original
            if dest:
                try: status['drive_move'] = drive_move(status['drive'], dest)
                except Exception as e: status['drive_move'] = f'not moved: {e}'[:200]
            status['name'] = name
        elif job.get('step') == 'sfxref':  # sound library + reference edit, same runner so sounds can be matched
            import analyze
            lib = analyze.sfxlib({'folder': job['sfx_folder']}, outdir, status)
            analyze.ref(job, src, outdir, status, lib)
        elif job.get('step') == 'reelref':  # framed-landscape reel in the reference style
            import reelref
            if job.get('clip'):  # long source: work on a short re-encoded piece, word times shifted to match
                a, b = job['clip']
                sub = os.path.join(WORK, 'clip.mp4')
                sh(['ffmpeg', '-y', '-v', 'error', '-ss', f'{a:.3f}', '-i', src, '-t', f'{b - a:.3f}', '-c:v', 'libx264', '-preset', 'veryfast',
                    '-crf', '14', '-c:a', 'aac', '-b:a', '256k', sub])
                job['words'] = [{**w, 's': round(w['s'] - a, 3), 'e': round(w['e'] - a, 3)} for w in job['words']]
                src = sub
            variants = job.get('variants') or [{'title': job.get('title'), 'drive_name': job.get('drive_name', job_id + '.mp4')}]
            status['variants'] = []
            for k, v in enumerate(variants):
                job['title'] = v['title']
                if v.get('title_cy'): job['title_cy'] = v['title_cy']
                res, segs = reelref.render(job, src, outdir, reelref.get_file_cloud)
                fin = os.path.join(outdir, 'final.mp4'); rec = {'name': v['drive_name'], 'result': res}
                os.replace(os.path.join(outdir, 'preview.mp4'), os.path.join(outdir, f'preview-v{k + 1}.mp4'))
                if job.get('drive_folder'):
                    from course import drive_put
                    rec['drive'] = drive_put(fin, v['drive_name'], job['drive_folder'])
                    if job.get('drive_to'):
                        try: rec['drive_move'] = drive_move(rec['drive'], job['drive_to'])
                        except Exception as e: rec['drive_move'] = f'not moved: {e}'[:200]
                    os.remove(fin)
                status['variants'].append(rec)
            status['result'] = status['variants'][-1]['result']
        elif job.get('step') == 'watch':  # Gemini watches the video with sound and logs the edit
            import watch
            watch.watch(job, src, outdir, status)
        elif job.get('step') == 'andres2':  # 16:9 version (andres2.py)
            import andres, andres2
            status['result'] = andres2.render(job, src, outdir, andres.sfx_cloud, andres2.music_cloud)
            fin = os.path.join(outdir, 'final.mp4')
            if job.get('drive_folder'):
                from course import drive_put
                status['drive'] = drive_put(fin, job.get('drive_name', job_id + '.mp4'), job['drive_folder'])
                os.remove(fin)
        elif job.get('step') == 'andres':  # talking head in the Andres Contreras-Grassi style (andres.py)
            import andres
            status['result'] = andres.render(job, src, outdir, andres.sfx_cloud)
            fin = os.path.join(outdir, 'final.mp4')
            if job.get('drive_folder'):
                from course import drive_put
                status['drive'] = drive_put(fin, job.get('drive_name', job_id + '.mp4'), job['drive_folder'])
                os.remove(fin)
        elif job.get('step') == 'render':
            status['result'], segs = render(job, src, outdir)
            status['check'] = check(os.path.join(outdir, 'final.mp4'), job['words'], segs, bool(job.get('verify')))
            status['edges'] = dict(LAST_EDGE_REPORT)
            status['recovered'] = list(RECOVERED)
            status['clamped'] = list(CLAMPED); status['accent_skipped'] = list(ACC_SKIPPED)
            status['segs'] = [[round(a, 3), round(b, 3)] for a, b in segs]
            if SFX_AUTO:
                import sfxauto
                status['sfx_auto'] = dict(SFX_AUTO)
                status['sfx_auto']['mix_check'] = sfxauto.check_mix(os.path.join(outdir, 'final.mp4'), SFX_AUTO.get('placed', []))
            if job.get('listen', True):  # always hear the result before it goes anywhere
                status['listen'] = listen(os.path.join(outdir, 'final.mp4'), outdir, job['words'], segs)
            if job.get('drive_folder') and job.get('upload', True):
                fin = os.path.join(outdir, 'final.mp4')
                if os.path.getsize(fin) > 40 * 1048576:  # big: resumable upload, and keep it out of the results branch
                    from course import drive_put
                    status['drive'] = drive_put(fin, job.get('drive_name', job_id + '.mp4'), job['drive_folder'])
                    os.remove(fin)
                else:
                    status['drive'] = drive_upload(fin, job.get('drive_name', job_id + '.mp4'), job['drive_folder'])
                if job.get('drive_to'):  # move the file itself into a ready-made folder (safe with parallel versions)
                    status['drive_move'] = drive_move(status['drive'], job['drive_to'])
                elif job.get('drive_parent'):  # put the video's folder where Firdaws keeps it
                    status['drive_move'] = drive_move(drive_parent_of(status['drive']), job['drive_parent'])
        else:
            raise ValueError('Unknown step: ' + str(job.get('step')))
        status['ok'] = True
    except StopIteration:
        pass
    except Exception as e:
        status['ok'] = False
        status['error'] = f'{type(e).__name__}: {e}'
        status['trace'] = traceback.format_exc()[-3000:]
    status['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(status, open(os.path.join(outdir, 'status.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in status.items() if k != 'trace'}, indent=1), flush=True)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(p)
