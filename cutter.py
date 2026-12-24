"""Long-form cutter v2: audio-aware pauses, module title cards, source fps, chapter marks.

cut_part2(src, words, cut, opts, out) -> info dict
  opts: lead_in (s, part 1 only), cards [{word, num, title}], marks [{word, label}],
        sample {card: num, before: s, after: s} (render only a short clip around one card)
"""
import json, math, os, re, subprocess, wave
import numpy as np
import render as R

SR = 48000
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts', 'inter-latin-800-italic.woff')


def sh(cmd):
    print('+', ' '.join(str(c) for c in cmd[:12]), flush=True)
    subprocess.run(cmd, check=True)


# ---------- audio ----------
def decode_wav(src, path):
    sh(['ffmpeg', '-y', '-v', 'error', '-i', src, '-vn', '-af', 'aresample=48000:async=1:first_pts=0', '-ac', '2', '-ar', str(SR), path])


def energy(path):
    """dB per 20 ms frame."""
    with wave.open(path, 'rb') as w:
        n = w.getnframes(); hop = SR // 50; out = []
        while True:
            b = w.readframes(hop * 3000)
            if not b:
                break
            a = np.frombuffer(b, dtype=np.int16).reshape(-1, 2).astype(np.float32).mean(axis=1)
            m = len(a) // hop
            if m:
                fr = a[:m * hop].reshape(m, hop)
                out.append(20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-3))
    return np.concatenate(out) if out else np.zeros(1)


class Voice:
    def __init__(self, db, words, kept):
        idx = []
        for i in kept[:: max(1, len(kept) // 400)]:
            a, b = int(words[i]['s'] * 50), int(words[i]['e'] * 50)
            idx.extend(range(a, min(b, len(db))))
        speech = float(np.median(db[idx])) if idx else float(np.percentile(db, 70))
        noise = float(np.percentile(db, 10))
        self.thr = max(noise + 10, speech - 18)
        self.db = db
        self.info = {'speech_db': round(speech, 1), 'noise_db': round(noise, 1), 'thr_db': round(self.thr, 1)}

    def runs(self, a, b, min_len=0.12, bridge=0.15):
        """voiced runs (start, end) in [a, b)."""
        i0, i1 = max(0, int(a * 50)), min(len(self.db), int(b * 50))
        if i1 <= i0:
            return []
        v = self.db[i0:i1] > self.thr
        out, st = [], None
        for j, x in enumerate(v):
            t = (i0 + j) / 50
            if x and st is None:
                st = t
            if not x and st is not None:
                out.append([st, t]); st = None
        if st is not None:
            out.append([st, i1 / 50])
        merged = []
        for r in out:
            if merged and r[0] - merged[-1][1] <= bridge:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        return [tuple(r) for r in merged if r[1] - r[0] >= min_len]


# ---------- segments ----------
CUT_TAIL = 0.35  # seconds kept after the last word before cut words


def build_segs(words, cut, voice, dur, lead_in=0.0, breaks=(), sent_pause=0.6, mid_pause=0.35, missed_speech=True, keep_upto=0.0):
    """Returns (segs, seg_first_word) with segs [(a, b)] in source seconds."""
    kept = [i for i in range(len(words)) if i not in cut]
    items = []  # (s, e, sentence_end, hard_before, word_index or None)
    prev = None
    for i in kept:
        w = words[i]; s, e = w['s'], w['e']
        if e - s > 1.0:  # stretched word: trim to the voiced part
            rr = voice.runs(s, e + 0.1)
            if rr:
                s, e = max(s, rr[0][0] - 0.05), min(e, rr[-1][1] + 0.08)
        hard = prev is None or i != prev + 1 or i in breaks
        if not hard and items and missed_speech:
            ps, pe = items[-1][0], items[-1][1]
            for r in voice.runs(pe + 0.1, s - 0.1, min_len=0.2):  # speech the transcript missed
                items.append((r[0], r[1], False, False, None))
        items.append((s, e, bool(re.search(r'[.?!]$', w['t'])), hard, i))
        prev = i
    segs, first = [], []
    cur_a, pend = None, None
    for n, (s, e, sent, hard, wi) in enumerate(items):
        if cur_a is None:
            if n == 0:
                cur_a = s - (lead_in if lead_in else 0.15)
                if wi and wi - 1 in cut:
                    cur_a = max(cur_a, words[wi - 1]['e'] + 0.02)
            else:
                cur_a = pend
            first.append(wi)
        nxt = items[n + 1] if n + 1 < len(items) else None
        if nxt is None:
            segs.append((cur_a, min(dur, e + 0.5))); break
        gap = nxt[0] - e
        tgt = sent_pause if sent else mid_pause
        if nxt[3]:
            j = nxt[4]
            if wi is not None and wi + 1 in cut:  # cut words follow: stop before them
                end = min(e + CUT_TAIL, max(e + 0.03, words[wi + 1]['s'] - 0.02))
                start = max(nxt[0] - 0.13, words[j - 1]['e'] + 0.02) if j and j - 1 in cut else nxt[0] - 0.13
                start = min(start, nxt[0] - 0.02)
            else:  # break for a card, no cut words between
                end, start = e + min(0.25, max(0.0, gap) * 0.6), nxt[0] - min(0.13, max(0.0, gap) * 0.4)
            segs.append((cur_a, max(cur_a + 0.05, end))); cur_a = None; pend = start
        elif gap <= max(tgt + 0.15, keep_upto):
            continue
        else:
            segs.append((cur_a, e + tgt * 0.7)); cur_a = nxt[0] - tgt * 0.3
            first.append(nxt[4])
    # clamp + merge overlaps
    out, fw = [], []
    for (a, b), f in zip(segs, first):
        a, b = max(0.0, a), min(dur, b)
        if b - a < 0.05:
            continue
        if out and a <= out[-1][1] and f not in breaks:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b)); fw.append(f)
    return out, fw


# ---------- title card ----------
def ease(x):
    x = min(1.0, max(0.0, x)); return 1 - (1 - x) ** 3


def ease_io(x):
    x = min(1.0, max(0.0, x)); return 3 * x * x - 2 * x * x * x


def text_mask(text, size):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(FONT, size)
    asc, desc = f.getmetrics()
    d = ImageDraw.Draw(Image.new('L', (10, 10)))
    l, _, r, _ = d.textbbox((0, 0), text, font=f, anchor='ls')
    im = Image.new('L', (r - l + 16, asc + desc + 8), 0)
    ImageDraw.Draw(im).text((8 - l, 4 + asc), text, font=f, fill=255, anchor='ls')
    return np.asarray(im, dtype=np.float32) / 255.0


def card_audio(n, fr, ticks=()):
    rng = np.random.default_rng(7)
    out = np.zeros((n, 2), np.float32)

    def whoosh(at, length, amp):
        m = int(length * SR); s = int(at * SR)
        x = rng.standard_normal(m).astype(np.float32)
        for k in (9, 9, 5):
            x = np.convolve(x, np.ones(k) / k, mode='same')
        t = np.linspace(0, 1, m)
        env = np.sin(np.pi * np.clip(t / 0.35, 0, 1) / 2) * np.exp(-3.5 * np.clip(t - 0.35, 0, None))
        y = x * env * amp / (np.abs(x).max() + 1e-6)
        e = min(n, s + m)
        out[s:e, 0] += y[:e - s] * 0.9; out[s:e, 1] += y[:e - s]

    def tick(at, amp):
        m = int(0.025 * SR); s = int(at * SR)
        t = np.arange(m) / SR
        x = rng.standard_normal(m).astype(np.float32)
        x = x - np.convolve(x, np.ones(4) / 4, mode='same')  # bright click
        y = (x * 0.6 + np.sin(2 * np.pi * 2400 * t) * 0.4) * np.exp(-t / 0.004)
        y = y * amp / (np.abs(y).max() + 1e-6)
        e = min(n, s + m)
        out[s:e, 0] += y[:e - s]; out[s:e, 1] += y[:e - s] * 0.9
    whoosh(0.02, 0.55, 0.09)
    for j, t0 in enumerate(ticks):
        tick(t0, 0.045 * (0.85 + 0.3 * ((j * 37) % 7) / 7))
    return (np.clip(out, -1, 1) * 32767).astype(np.int16)


def make_card(path, w, h, fr, num, title, secs=3.6):
    n = int(round(secs * fr))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    bg = 255 - 105 * np.clip((r - 0.42) / 0.75, 0, 1) ** 1.5
    head = text_mask(f'Module #{num}', int(h * 0.085))
    size = int(h * 0.058)
    full = text_mask(title, size)
    # letter-by-letter: masks of each prefix, cropped to the full width
    t_start, step = 0.95, min(0.055, 1.1 / max(1, len(title)))
    prefixes, ticks = [], []
    for i in range(1, len(title) + 1):
        if title[i - 1] != ' ':
            prefixes.append((t_start + step * (i - 1), text_mask(title[:i], size)))
            ticks.append(t_start + step * (i - 1))
    gap = int(h * 0.012)
    total = head.shape[0] + gap + full.shape[0]
    head_end = h / 2 - total / 2 + head.shape[0] / 2
    sub_cy = head_end + head.shape[0] / 2 + gap + full.shape[0] / 2
    wav = os.path.join(os.path.dirname(path) or '.', 'card.wav')
    with wave.open(wav, 'wb') as wo:
        wo.setnchannels(2); wo.setsampwidth(2); wo.setframerate(SR)
        wo.writeframes(card_audio(int(round(n / fr * SR)), fr, ticks).tobytes())
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-r', str(fr), '-i', '-',
                          '-i', wav, '-c:v', 'libx264', '-preset', 'fast', '-crf', os.environ.get('CUT_CRF', '19'), '-pix_fmt', 'yuv420p', '-r', str(fr), '-g', str(fr * 2),
                          '-c:a', 'aac', '-b:a', '192k', '-ar', str(SR), '-ac', '2', '-shortest', '-movflags', '+faststart', path], stdin=subprocess.PIPE)

    def put(frame, m, x0, cy, alpha):
        if alpha <= 0.01:
            return
        mh, mw = m.shape
        x0, y0 = int(round(x0)), int(round(cy - mh / 2))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + mw), min(h, y0 + mh)
        if xb <= xa or yb <= ya:
            return
        mm = m[ya - y0:yb - y0, xa - x0:xb - x0] * alpha
        frame[ya:yb, xa:xb] = frame[ya:yb, xa:xb] * (1 - mm) + 17 * mm
    left = w / 2 - full.shape[1] / 2
    for i in range(n):
        t = i / fr
        frame = bg.copy()
        out_a = 1 - ease((t - (secs - 0.32)) / 0.28)
        a = ease(t / 0.45) * out_a
        k = ease_io((t - 0.8) / 0.4)
        put(frame, head, w / 2 - head.shape[1] / 2, h / 2 + (head_end - h / 2) * k + 14 * (1 - ease(t / 0.45)), a)
        cur = None
        for t0, m in prefixes:
            if t >= t0:
                cur = m
        if cur is not None:
            put(frame, cur, left, sub_cy, out_a)
        p.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    os.remove(wav)
    return n / fr


# ---------- encoding ----------
def video_info(src):
    info = R.probe(src)
    v = next(s for s in info['streams'] if s['codec_type'] == 'video')
    w, h = int(v['width']), int(v['height'])
    rot = abs(int(float((v.get('tags') or {}).get('rotate', 0) or 0)))
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd:
            rot = abs(int(sd['rotation']))
    if rot in (90, 270):
        w, h = h, w
    num, den = (v.get('avg_frame_rate') or v.get('r_frame_rate') or '30/1').split('/')
    fps = float(num) / float(den or 1) if float(den or 1) else 30
    fr = 60 if fps >= 50 else 30
    if w > 1920:
        h = int(round(h * 1920 / w / 2) * 2); w = 1920
    w, h = w - w % 2, h - h % 2
    return float(info['format']['duration']), w, h, fr


def encode_group(src, full_wav, segs, w, h, fr, out, work):
    segs = [(round(a * fr) / fr, round(b * fr) / fr) for a, b in segs]
    segs = [(a, b) for a, b in segs if b > a]
    x0 = max(0.0, segs[0][0] - 2.0)
    expr = '+'.join(f'between(t,{a - x0 - 1 / fr / 2:.4f},{b - x0 - 1 / fr / 2:.4f})' for a, b in segs)
    cw = os.path.join(work, 'grp.wav')
    with wave.open(full_wav, 'rb') as wi, wave.open(cw, 'wb') as wo:
        wo.setparams(wi.getparams()); n = wi.getnframes()
        for a, b in segs:
            i, j = min(n, round(a * SR)), min(n, round(b * SR))
            wi.setpos(i); data = wi.readframes(j - i)
            need = (round(b * SR) - round(a * SR)) * 4
            wo.writeframes(data + b'\0' * max(0, need - len(data)))
    fs = os.path.join(work, 'filter.txt')
    open(fs, 'w').write(f"[0:v]fps={fr},scale={w}:{h},setsar=1,select='{expr}',setpts=N/{fr}/TB[v]")
    sh(['ffmpeg', '-y', '-v', 'error', '-ss', f'{x0:.3f}', '-to', f'{segs[-1][1] + 1:.3f}', '-i', src, '-i', cw, '-filter_complex_script', fs,
        '-map', '[v]', '-map', '1:a', '-c:v', 'libx264', '-preset', 'fast', '-crf', os.environ.get('CUT_CRF', '19'), '-pix_fmt', 'yuv420p', '-r', str(fr), '-g', str(fr * 2),
        '-c:a', 'aac', '-b:a', '192k', '-ar', str(SR), '-ac', '2', '-movflags', '+faststart', out])
    os.remove(cw)
    return sum(b - a for a, b in segs), segs


def snap_quiet(voice, t, win=0.25, direction=-1):
    """nearest quiet moment (below the speech threshold) to t, looking only outward (-1 earlier for a cut's start,
    +1 later for its end) so the cut grows to a clean edge instead of shrinking"""
    if voice is None:
        return t
    i = int(round(t * 50))
    for d in range(0, int(win * 50) + 1):
        j = i + direction * d
        if 0 <= j < len(voice.db) and voice.db[j] < voice.thr:
            return j / 50
    return t


def apply_cut_ranges(segs, fw, ranges, voice=None):
    """remove extra stretches of SOURCE time (found by listening), e.g. a retake the transcript missed"""
    for r in ranges:
        x, y = r[:2]
        if len(r) < 3:   # a third value means "exactly here"
            x, y = snap_quiet(voice, x, direction=-1), snap_quiet(voice, y, direction=1)
        ns, nf = [], []
        for (a, b), f in zip(segs, fw):
            if y <= a or x >= b:
                ns.append((a, b)); nf.append(f)
            else:
                if x - a > 0.05:
                    ns.append((a, x)); nf.append(f)
                if b - y > 0.05:
                    ns.append((y, b)); nf.append(None)
        segs, fw = ns, nf
    return segs, fw


def plan_segs(src, words, cut, opts, work):
    """the same segments cut_part2 would keep (for listening checks), plus the decoded source wav and voice"""
    dur, w, h, fr = video_info(src)
    full = os.path.join(work, 'full.wav'); decode_wav(src, full)
    db = energy(full)
    kept = [i for i in range(len(words)) if i not in cut]
    voice = Voice(db, words, kept)
    segs, fw = build_segs(words, cut, voice, dur, opts.get('lead_in', 0.0), set())
    segs, fw = apply_cut_ranges(segs, fw, opts.get('cut_ranges', []), voice)
    unworded = []
    prev = None
    for i in kept:
        if prev is not None and i == prev + 1:
            for r in voice.runs(words[prev]['e'] + 0.1, words[i]['s'] - 0.1, min_len=0.2):
                if r[1] - r[0] >= 0.5:
                    unworded.append({'a': round(r[0], 2), 'b': round(r[1], 2), 'after': prev})
        prev = i
    return segs, full, voice, unworded


def cut_part2(src, words, cut, opts, out):
    work = os.path.join(R.WORK, 'cut'); os.makedirs(work, exist_ok=True)
    dur, w, h, fr = video_info(src)
    full = os.path.join(work, 'full.wav'); decode_wav(src, full)
    db = energy(full)
    kept = [i for i in range(len(words)) if i not in cut]
    voice = Voice(db, words, kept)
    cards = {c['word']: c for c in opts.get('cards', [])}
    segs, fw = build_segs(words, cut, voice, dur, opts.get('lead_in', 0.0), set(cards))
    segs, fw = apply_cut_ranges(segs, fw, opts.get('cut_ranges', []), voice)
    # groups split at cards
    plan = []  # ('segs', [...]) / ('card', card)
    for s, f in zip(segs, fw):
        if f in cards:
            plan.append(('card', cards[f])); plan.append(('segs', []))
        if not plan or plan[-1][0] != 'segs':
            plan.append(('segs', []))
        plan[-1][1].append(s)
    plan = [p for p in plan if p[0] == 'card' or p[1]]
    chunk = opts.get('chunk')  # (i, n): render only slice i of n, split by duration
    if chunk:
        flat = [('card', v) if kind == 'card' else ('seg', x) for kind, v in plan for x in ([v] if kind == 'card' else v)]
        dl = [3.6 if k_ == 'card' else x[1] - x[0] for k_, x in flat]
        tot, ci, cn = sum(dl), chunk[0], chunk[1]
        lo, hi, acc, idx = tot * ci / cn, tot * (ci + 1) / cn, 0.0, []
        for j, d_ in enumerate(dl):
            mid = acc + d_ / 2
            if lo <= mid < hi or (ci == cn - 1 and mid >= hi):
                idx.append(j)
            acc += d_
        own = set(idx)
        plan = []
        for j in idx:
            k_, x = flat[j]
            if k_ == 'card':
                plan.append(('card', x))
            else:
                if not plan or plan[-1][0] != 'segs':
                    plan.append(('segs', []))
                plan[-1][1].append(x)
        chunk_segs = [flat[j][1] for j in idx if flat[j][0] == 'seg']
        chunk_cards = {flat[j][1]['num'] for j in idx if flat[j][0] == 'card'}
    sample = opts.get('sample')
    if sample:
        ci = next(i for i, p in enumerate(plan) if p[0] == 'card' and p[1]['num'] == sample['card'])
        before = plan[ci - 1][1] if ci > 0 and plan[ci - 1][0] == 'segs' else []
        after = plan[ci + 1][1] if ci + 1 < len(plan) and plan[ci + 1][0] == 'segs' else []
        bb, acc = [], 0.0
        for a, b in reversed(before):
            if acc >= sample.get('before', 6):
                break
            take = min(b - a, sample.get('before', 6) - acc); bb.insert(0, (b - take, b)); acc += take
        aa, acc = [], 0.0
        for a, b in after:
            if acc >= sample.get('after', 9):
                break
            take = min(b - a, sample.get('after', 9) - acc); aa.append((a, a + take)); acc += take
        plan = [('segs', bb), plan[ci], ('segs', aa)]
        plan = [p for p in plan if p[0] == 'card' or p[1]]
    pieces, t, seg_out, card_out = [], 0.0, [], []
    for n, (kind, val) in enumerate(plan):
        pth = os.path.join(work, f'piece{n}.mp4')
        if kind == 'card':
            d = make_card(pth, w, h, fr, val['num'], val['title'])
            card_out.append({'num': val['num'], 'title': val['title'], 't': round(t, 2)})
        else:
            d, fsegs = encode_group(src, full, val, w, h, fr, pth, work)
            o = t
            for a, b in fsegs:
                seg_out.append((a, b, o)); o += b - a
        d = float(R.probe(pth)['format']['duration'])
        pieces.append(pth); t += d
    lst = os.path.join(work, 'list.txt')
    open(lst, 'w').write(''.join(f"file '{p}'\n" for p in pieces))
    sh(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-movflags', '+faststart', out])
    for p in pieces:
        os.remove(p)
    os.remove(full)

    def to_out(s):
        for a, b, o in seg_out:
            if s < b:
                return o + max(0.0, s - a)
        return t
    marks = []
    for m in opts.get('marks', []):
        if chunk:
            if m.get('card'):
                if m['card'] not in chunk_cards:
                    continue
            else:
                st_ = words[m['word']]['s'] - 0.15
                if not any(st_ < b for a, b in chunk_segs) or (chunk[0] > 0 and st_ < chunk_segs[0][0] - 0.5):
                    continue
        if m.get('card'):
            c = next((c for c in card_out if c['num'] == m['card']), None)
            if c:
                marks.append({'label': m['label'], 't': c['t']}); continue
        marks.append({'label': m['label'], 't': round(to_out(words[m['word']]['s'] - 0.15), 2)})
    o = R.probe(out)
    return {'raw_s': round(dur, 1), 'size': [w, h], 'fps': fr, 'pieces': len(segs), 'cards': card_out, 'marks': marks, 'voice': voice.info,
            'out_s': round(float(o['format']['duration']), 2),
            'out_streams': [(x['codec_type'], x.get('duration')) for x in o['streams']]}
