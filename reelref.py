"""Reel in the "framed landscape" style (reference: iamcameronengland).

Layout 1080x1920: black, lowercase two-line title on top, the 16:9 footage as a band in the middle,
small clean captions inside the band, coloured / big words for key moments, white cards,
stock-video cutaways, punch-in and black-and-white moments. Text is drawn frame by frame (PIL) so
it can fade and count like the reference.

job (step "reelref"):
  words (with "cut" flags), title ["line 1", "line 2"], grade (ffmpeg filter), pace {sent_pause, mid_pause, keep_upto}
  face [x, y] (0..1 in the source frame, for punch-ins), close_z
  shots  [{w, we, kind: "close" | "bw"}]
  broll  [{url | drive, w, we, from, cy, cap_y}]          stock VIDEO only
  cards  [{w, we, text}]                                   white card, dark text
  emph   [{w, we, text, style: green|white|hero|counter, pre, from, to, prefix, suffix, y}]
"""
import json, math, os, re, subprocess
import numpy as np

FPS = 30
W, H = 1080, 1920
BW, BH, BY = 1080, 664, 720          # footage band
LY, LH = 440, 1120                   # text layer covers title + band + captions below
ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/reel')
WHITE = (236, 236, 237)
GREEN = (45, 215, 115)
CARD_BG = (235, 234, 240)
CARD_FG = (31, 30, 34)
KEEP_CAPS = {'i', "i'm", "i'll", "i've", "i'd", 'allah', 'muslim', 'inshaallah', "bi'idnillah", 'ok'}


def font(size, weight=700, italic=False):
    from PIL import ImageFont
    n = f"poppins-latin-{weight}-{'italic' if italic else 'normal'}.woff"
    return ImageFont.truetype(os.path.join(ROOT, 'fonts', n), size)


def style_word(t):
    t = re.sub(r'[.,;:!?]+$', '', t.strip())
    if t.lower() in KEEP_CAPS:
        return {'i': 'I', "i'm": "I'm", "i'll": "I'll", "i've": "I've", "i'd": "I'd"}.get(t.lower(), t[0].upper() + t[1:])
    if len(t) > 1 and t[0].isupper() and not t[1:].isupper():
        return t[0].lower() + t[1:]
    return t


# ---------- drawing (each returns an RGBA image the size of the layer) ----------
def _blank():
    from PIL import Image
    return Image.new('RGBA', (W, LH), (0, 0, 0, 0))


def _blur_layer(img, r, alpha_mul=1.0, tint=None):
    from PIL import ImageFilter, Image
    a = img.getchannel('A').filter(ImageFilter.GaussianBlur(r))
    if alpha_mul != 1:
        a = a.point(lambda v: min(255, int(v * alpha_mul)))
    col = Image.new('RGBA', img.size, tint + (0,) if tint else (0, 0, 0, 0))
    col.putalpha(a)
    return col


def draw_text(lines, size, color, cy, weight=700, italic=False, shadow=True, glow=None, track=-0.01, cx=W / 2):
    """lines: list of strings; cy: centre y in LAYER coordinates."""
    from PIL import Image, ImageDraw
    img = _blank(); d = ImageDraw.Draw(img)
    f = font(size, weight, italic)
    pitch = size * 1.32
    y0 = cy - (len(lines) - 1) * pitch / 2
    for k, line in enumerate(lines):
        # manual tracking: draw char by char
        widths = [d.textlength(ch, font=f) + size * track for ch in line]
        x = cx - sum(widths) / 2
        for ch, wdt in zip(line, widths):
            d.text((x, y0 + k * pitch), ch, font=f, fill=color + (255,), anchor='lm')
            x += wdt
    out = _blank()
    if shadow:
        sh = _blur_layer(img, max(2, size * 0.14), 0.75, (0, 0, 0))
        from PIL import ImageChops
        sh2 = Image.new('RGBA', img.size, (0, 0, 0, 0)); sh2.paste(sh, (0, max(1, int(size * 0.05))))
        out = Image.alpha_composite(out, sh2)
    if glow:
        out = Image.alpha_composite(out, _blur_layer(img, size * 0.45, 0.55, glow))
        out = Image.alpha_composite(out, _blur_layer(img, size * 0.16, 0.9, glow))
    return Image.alpha_composite(out, img)


def draw_card(text, size=46):
    """White full-band card with dark text (soft vignette like the reference)."""
    from PIL import Image, ImageDraw
    img = _blank()
    band = Image.new('RGBA', (BW, BH), CARD_BG + (255,))
    # gentle vignette
    yy, xx = np.mgrid[0:BH, 0:BW]
    r = np.sqrt(((xx - BW / 2) / (BW / 2)) ** 2 + ((yy - BH / 2) / (BH / 2)) ** 2)
    dark = (np.clip(r - 0.55, 0, 1) * 22).astype(np.uint8)
    arr = np.asarray(band).copy(); arr[..., :3] = np.clip(arr[..., :3].astype(int) - dark[..., None], 0, 255)
    band = Image.fromarray(arr)
    img.paste(band, (0, BY - LY))
    t = draw_text([text], size, CARD_FG, BY - LY + BH / 2, shadow=False)
    return img, t


# ---------- timeline ----------
def next_kept(words, i):
    j = i + 1
    while j < len(words) and words[j].get('cut'):
        j += 1
    return j if j < len(words) else None


def caption_groups(words, n=3, max_gap=0.45):
    groups, cur = [], []
    for i, w in enumerate(words):
        if w.get('cut'):
            if cur: groups.append(cur); cur = []
            continue
        if cur and w['s'] - words[cur[-1]]['e'] > max_gap:
            groups.append(cur); cur = []
        cur.append(i)
        if len(cur) >= n or re.search(r'[.?!,;:]$', w['t']):
            groups.append(cur); cur = []
    if cur: groups.append(cur)
    return groups


def build_elements(job, words, segs, out_dur, s2o):
    """Every visual text element with output times. Returns list of dicts {a, b, img or frames, fade, kind}."""
    els = []
    T = lambda i, end=False: s2o(words[i]['e'] if end else words[i]['s'], segs)
    def until(i, hold=0.25):
        j = next_kept(words, i)
        e = T(i, True) + hold
        return min(e, T(j) if j is not None else e + 0.3) if j is not None else min(out_dur, e + 0.3)

    # title (whole video)
    title = job.get('title') or []
    if title:
        els.append({'a': 0, 'b': out_dur + 1, 'img': draw_text(title, int(job.get('title_size', 37)), WHITE, int(job.get('title_cy', 638)) - LY, shadow=False), 'fade': 0})

    broll_iv = [(T(b['w']), until(b['we'], 0)) for b in job.get('broll') or []]
    busy = []  # spans where captions are replaced
    for c in job.get('cards') or []:
        a, b = T(c['w']), until(c['we'], 0.15)
        bg, txt = draw_card(c['text'], int(c.get('size', 46)))
        els.append({'a': a, 'b': b, 'img': bg, 'fade': 0})
        els.append({'a': a + 0.03, 'b': b, 'img': txt, 'fade': 0.12})
        busy.append((a, b))
    for em in job.get('emph') or []:
        a, b = T(em['w']), until(em['we'], float(em.get('hold', 0.3)))
        on_broll = any(x <= a < y for x, y in broll_iv)
        cy = BY - LY + BH * float(em.get('y', 0.47 if on_broll else job.get('emph_y', 0.68)))
        st = em.get('style', 'white')
        if st == 'counter':
            frames = []
            v0, v1 = float(em.get('from', 0)), float(em['to'])
            dur = float(em.get('count_s', 0.55))
            cache = {}
            def frame_at(t, v0=v0, v1=v1, dur=dur, em=em, cy=cy, cache=cache):
                x = min(1.0, max(0.0, (t) / dur)); x = 1 - (1 - x) ** 3
                v = int(round(v0 + (v1 - v0) * x))
                if v not in cache:
                    cache[v] = draw_text([f"{em.get('prefix', '$')}{v}{em.get('suffix', '')}"], int(em.get('size', 82)), GREEN, cy, glow=GREEN, shadow=False)
                return cache[v]
            els.append({'a': a, 'b': b, 'fn': frame_at, 'fade': 0.08})
        elif st == 'hero':
            pre = em.get('pre')
            big = draw_text([em['text']], int(em.get('size', 112)), WHITE, cy + 12, italic=True, glow=(255, 255, 255), shadow=True)
            if pre:
                els.append({'a': T(em['pre_w']) if em.get('pre_w') is not None else a - 0.4, 'b': b,
                            'img': draw_text([pre], 34, WHITE, cy - 58), 'fade': 0.06})
            els.append({'a': a, 'b': b, 'img': big, 'fade': 0.1})
        elif st == 'green':
            els.append({'a': a, 'b': b, 'img': draw_text([em['text']], int(em.get('size', 56)), GREEN, cy, glow=GREEN, shadow=False), 'fade': 0.07})
        else:  # big white
            size = int(em.get('size', 60 if on_broll else 58))
            els.append({'a': a, 'b': b, 'img': draw_text([em['text']], size, WHITE, cy, glow=(255, 255, 255) if em.get('glow') else None), 'fade': 0.07})
        busy.append((a - 0.02, b))

    # captions: 1-3 words, each word appears as it is spoken
    for g in caption_groups(words, int(job.get('cap_n', 3))):
        ga = T(g[0])
        j = next_kept(words, g[-1])
        gb = min(T(g[-1], True) + 0.3, T(j) if j is not None else out_dur)
        if any(x <= ga < y for x, y in busy) or any(ga < x < gb for x, y in busy):
            # clip around the emphasis
            for x, y in busy:
                if x <= ga < y: ga = y
                if ga < x < gb: gb = x
            if gb - ga < 0.12:
                continue
        on_broll = next((bdef for bdef, (x, y) in zip(job.get('broll') or [], broll_iv) if x <= ga < y), None)
        cy = BY - LY + BH * (float(on_broll.get('cap_y', 0.48)) if on_broll else float(job.get('cap_y', 0.72)))
        texts = [style_word(words[i]['t']) for i in g]
        starts = [max(ga, T(i)) for i in g]
        for k in range(len(g)):
            a = starts[k]
            b = min(gb, starts[k + 1] if k + 1 < len(g) else gb)
            if any(x <= a < y for x, y in busy):
                continue
            if b - a < 0.02:
                continue
            els.append({'a': a, 'b': b, 'img': draw_text([' '.join(texts[:k + 1])], int(job.get('cap_size', 34)), WHITE, cy),
                        'fade': 0.06 if k == 0 else 0, 'cap': True})
    return els


def render_layer(els, out_dur, path_or_pipe):
    """Write RGBA frames (W x LH) for the whole video to a file object."""
    from PIL import Image
    n = int(math.ceil(out_dur * FPS))
    arrs = {}
    def arr(img):
        k = id(img)
        if k not in arrs:
            a = np.asarray(img).astype(np.float32) / 255.0
            ys, xs = np.where(a[..., 3] > 0.003)
            if len(ys) == 0:
                arrs[k] = None
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                arrs[k] = (y0, x0, a[y0:y1, x0:x1].copy())
        return arrs[k]
    blank = np.zeros((LH, W, 4), np.uint8).tobytes()
    last_key, last_bytes = None, None
    for fi in range(n):
        t = fi / FPS
        vis = []
        for e in els:
            if e['a'] <= t < e['b']:
                op = min(1.0, (t - e['a']) / e['fade']) if e.get('fade') else 1.0
                img = e['fn'](t - e['a']) if 'fn' in e else e['img']
                vis.append((img, round(op, 3)))
        key = tuple((id(i), o) for i, o in vis)
        if key == last_key:
            path_or_pipe.write(last_bytes); continue
        if not vis:
            b = blank
        else:
            acc = np.zeros((LH, W, 4), np.float32)  # premultiplied
            for img, op in vis:
                r = arr(img)
                if r is None: continue
                y0, x0, a = r
                h, w = a.shape[:2]
                al = a[..., 3:4] * op
                reg = acc[y0:y0 + h, x0:x0 + w]
                reg[..., :3] = a[..., :3] * al + reg[..., :3] * (1 - al)
                reg[..., 3:4] = al + reg[..., 3:4] * (1 - al)
            out = acc.copy()
            m = out[..., 3:4] > 1e-4
            out[..., :3] = np.where(m, out[..., :3] / np.maximum(out[..., 3:4], 1e-4), 0)
            b = (np.clip(out, 0, 1) * 255).astype(np.uint8).tobytes()
        last_key, last_bytes = key, b
        path_or_pipe.write(b)


# ---------- video ----------
def ranges_expr(iv):
    return '+'.join(f'between(t,{a:.3f},{b:.3f})' for a, b in iv) or '0'


def render(job, src, outdir, get_file):
    import render as R, cutter
    info = R.probe(src)
    dur = float(info['format']['duration'])
    words = job['words']
    pace = job.get('pace') or {}
    audio16 = R.load_wav16(src, 'refine.wav')
    wav48 = os.path.join(WORK, 'nat.wav'); cutter.decode_wav(src, wav48)
    db = cutter.energy(wav48); os.remove(wav48)
    cutset = {i for i, w in enumerate(words) if w.get('cut')}
    voice = cutter.Voice(db, words, [i for i in range(len(words)) if i not in cutset])
    segs, _ = cutter.build_segs(words, cutset, voice, dur, 0.0, (), float(pace.get('sent_pause', 0.42)), float(pace.get('mid_pause', 0.28)),
                                False, float(pace.get('keep_upto', 0.5)))
    segs = R.refine_segs(segs, words, audio16, tail=float(pace.get('tail', 0.5)), head=0.2)
    segs = [[round(a, 4), round(b, 4)] for a, b in segs]
    out_dur = round(sum(e - s for s, e in segs), 4)
    s2o = R.src_to_out
    T = lambda i, end=False: s2o(words[i]['e'] if end else words[i]['s'], segs)

    def span(d, hold=0.0):
        a = T(d['w']); j = next_kept(words, d['we'])
        b = T(j) if j is not None else out_dur
        return a, min(out_dur, b + hold)

    # ---- inputs
    cmd = ['ffmpeg', '-y', '-v', 'error', '-stats']
    for s, e in segs:
        cmd += ['-ss', f'{s:.4f}', '-t', f'{e - s + 0.2:.4f}', '-i', src]
    brolls = []
    for b in job.get('broll') or []:
        a, e = span(b)
        if e - a < 0.2: continue
        p = get_file(b)
        cmd += ['-ss', f"{float(b.get('from', 0)):.3f}", '-t', f'{e - a + 0.15:.3f}', '-i', p]
        brolls.append((a, e, b))
    layer_idx = len(segs) + len(brolls)
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W}x{LH}', '-r', str(FPS), '-i', 'pipe:0']

    grade = job.get('grade', 'selectivecolor=greens=0 0.5 0.3 0:cyans=0 0.3 0.3 0,eq=contrast=1.15:brightness=-0.07:saturation=0.7:gamma=0.92,'
                             'colorbalance=rs=0.09:gs=-0.03:bs=-0.1:rm=0.08:gm=-0.04:bm=-0.08:rh=0.04:bh=-0.03,vignette=angle=0.75')
    fc, cat = [], ''
    for i, (s, e) in enumerate(segs):
        d = e - s
        fc.append(f"[{i}:v]fps={FPS},scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,trim=duration={d:.4f},setpts=PTS-STARTPTS[v{i}]")
        fc.append(f"[{i}:a]aresample=48000,atrim=duration={d:.4f},asetpts=PTS-STARTPTS,afade=t=in:d=0.008,afade=t=out:st={max(0, d - 0.012):.4f}:d=0.012[a{i}]")
        cat += f'[v{i}][a{i}]'
    fc.append(f"{cat}concat=n={len(segs)}:v=1:a=1[spk][aout]")
    fx, fy = job.get('face', [0.46, 0.32])
    z = float(job.get('close_z', 1.32))
    zw = int(math.ceil(BW * z / 2) * 2); zh = int(math.ceil(zw * 9 / 16 / 2) * 2)
    shots = job.get('shots') or []
    close_iv = [span(s_) for s_ in shots]
    bw_iv = [span(s_) for s_ in shots if s_.get('kind') == 'bw']
    fc.append('[spk]split=2[s1][s2]')
    fc.append(f'[s1]scale={BW}:{BH}:force_original_aspect_ratio=increase,crop={BW}:{BH}[wide]')
    fc.append(f'[s2]scale={zw}:{zh},crop={BW}:{BH}:{int((zw - BW) * fx)}:{int((zh - BH) * fy)}[close]')
    fc.append(f"[wide][close]overlay=0:0:enable='{ranges_expr(close_iv)}',{grade},setsar=1[band0]")
    last = 'band0'
    for k, (a, e, b) in enumerate(brolls):
        cy = float(b.get('cy', 0.5))
        fc.append(f"[{len(segs) + k}:v]fps={FPS},scale={BW}:{BH}:force_original_aspect_ratio=increase,"
                  f"crop={BW}:{BH}:(iw-{BW})/2:(ih-{BH})*{cy},{job.get('broll_grade', grade)},setsar=1,format=yuv420p,setpts=PTS-STARTPTS+{a:.3f}/TB[br{k}]")
        fc.append(f"[{last}][br{k}]overlay=0:0:eof_action=pass:enable='between(t,{a:.3f},{e:.3f})'[bb{k}]")
        last = f'bb{k}'
    if bw_iv:
        # fade to black-and-white over 0.18 s at the start of each range
        terms = [f"if(between(t,{a:.3f},{b:.3f}),max(0,1-(t-{a:.3f})/0.18),1)" for a, b in bw_iv]
        expr = terms[0]
        for t_ in terms[1:]:
            expr = f'min({expr},{t_})'
        fc.append(f"[{last}]hue=s='{expr}'[bwd]"); last = 'bwd'
    fc.append(f"[{last}]pad={W}:{H}:0:{BY}:black,format=yuv420p[full]")
    fc.append(f"[{layer_idx}:v]format=rgba[lay]")
    fc.append(f"[full][lay]overlay=0:{LY}:format=auto,format=yuv420p[vout]")
    fc.append('[aout]acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80,alimiter=limit=0.95[af]')
    script = os.path.join(WORK, 'reelref_filter.txt'); open(script, 'w').write(';\n'.join(fc))
    final = os.path.join(outdir, 'final.mp4')
    cmd += ['-filter_complex_script', script, '-map', '[vout]', '-map', '[af]', '-t', f'{out_dur:.3f}',
            '-c:v', 'libx264', '-preset', job.get('preset', 'medium'), '-crf', str(job.get('crf', 19)), '-pix_fmt', 'yuv420p', '-r', str(FPS),
            '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', final]

    els = build_elements(job, words, segs, out_dur, s2o)
    print('+', ' '.join(cmd)[:300], flush=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        render_layer(els, out_dur, p.stdin)
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError('ffmpeg failed')
    sh = lambda c: subprocess.run(c, check=True)
    sh(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', 'scale=540:960', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '30',
        '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', os.path.join(outdir, 'preview.mp4')])
    json.dump({'segments': segs, 'out_dur': out_dur, 'broll': [[a, e, b.get('name')] for a, e, b in brolls],
               'close': close_iv, 'bw': bw_iv}, open(os.path.join(outdir, 'timeline.json'), 'w'))
    return {'final_s': out_dur, 'pieces': len(segs), 'broll': len(brolls), 'elements': len(els),
            'final_mb': round(os.path.getsize(final) / 1048576, 1)}, segs


def get_file_cloud(b):
    d = os.path.join(WORK, 'stock'); os.makedirs(d, exist_ok=True)
    if b.get('drive'):
        p = os.path.join(d, b['drive'])
        if not os.path.exists(p):
            from course import drive_get
            drive_get(b['drive'], p)
        return p
    import requests, hashlib
    p = os.path.join(d, hashlib.md5(b['url'].encode()).hexdigest() + '.mp4')
    if not os.path.exists(p):
        for u in [b['url'].replace('-360.mp4', '-1080.mp4'), b['url'].replace('-360.mp4', '-720.mp4'), b['url']]:
            r = requests.get(u, timeout=120, headers={'User-Agent': 'Mozilla/5.0'})
            if r.status_code == 200 and len(r.content) > 10000:
                open(p, 'wb').write(r.content); break
        else:
            raise RuntimeError('could not download ' + b['url'])
    return p
