"""Talking-head edit in the Andres Contreras-Grassi style, adapted to 9:16.

Look: dark warm grade, wide / punch-in framing that alternates on sentences, small bold uppercase
captions in the lower third that build word by word, key words in coloured pills, keyword lists
that stack in on the left with a thin red line, a circular red badge, and full-screen light-grey
explainer scenes (blur-in words, cards, a typed definition card). Sounds are subtle: soft whooshes
into and out of scenes, quiet clicks as items land, keyboard under typed text.

job (step "andres"):
  drive_id, words (t = caption text, cut = hide), end (source seconds to stop at)
  crop_keep: share of the source height kept from the top (drops burned-in captions), face [x, y], close_z
  shots: word indices where the framing switches (starts wide)
  pills: [{w, we, c}]                      c = blue | red | green
  lists: [{w, we, title, items: [{w, text, c?}]}]
  badge: {w, we, lines: [..]}
  scenes: [{kind: faq | rows | define | choice, w, we, ...}]
  drive_folder, drive_name
"""
import json, math, os, re, subprocess
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 30
W, H = 1080, 1920
ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/reel')
COL = {'blue': (47, 107, 255), 'red': (236, 64, 64), 'green': (30, 185, 90), 'white': (255, 255, 255),
       'dark': (24, 24, 28), 'muted': (128, 128, 138)}
SND = {'whoosh_in': '1yJjhoZBloxpGzcMwHldKXxj0K-BJguB2',    # Essential/Woosh 2
       'whoosh_out': '1Fo35XGUBT19noEaiCp2LdmVUF-kanI5k',   # Essential/rm whoosh (low, soft)
       'soft_woosh': '1lh7uElewh9M7aoVPMfR_mlc5IgXz5Da8',   # Essential/Woosh 1
       'click': '1pUSAnnegqaYy6z3bUfooN0tuR5oCWWor',        # Essential/rm click (1)
       'tick': '14DRo_xggdJxGg8349Xyih4u_6m4NHoeQ',         # Click/click
       'typing': '1NLReVEhzvQucye9RL8hWX-n0eo_JLdTd'}       # Essential/Keyboard

_fonts = {}


def F(size, weight=700, italic=False):
    k = (size, weight, italic)
    if k not in _fonts:
        n = f"poppins-latin-{weight}-{'italic' if italic else 'normal'}.woff"
        _fonts[k] = ImageFont.truetype(os.path.join(ROOT, 'fonts', n), size)
    return _fonts[k]


def ease(p):
    p = max(0.0, min(1.0, p)); return 1 - (1 - p) ** 3


def back(p):
    p = max(0.0, min(1.0, p)); c = 1.70158
    return 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2


def tw(text, f, track=0):
    return f.getlength(text) + track * max(0, len(text) - 1)


def draw_text(d, xy, text, f, fill, track=0):
    if not track:
        d.text(xy, text, font=f, fill=fill); return
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill); x += f.getlength(ch) + track


def clean(t):
    return re.sub(r'[.,;:!]+$', '', t.strip()).replace('...', '')


def fade(img, op):
    if op >= 0.999: return img
    a = img.getchannel('A').point(lambda v: int(v * op))
    o = img.copy(); o.putalpha(a); return o


def blur_in(img, p, r=12):
    p = ease(p)
    if p >= 0.999: return img
    o = img.filter(ImageFilter.GaussianBlur(r * (1 - p))) if p < 0.97 else img
    return fade(o, p)


def text_img(text, f, fill, track=0, pad=24):
    w = int(tw(text, f, track)) + pad * 2
    asc, desc = f.getmetrics()
    im = Image.new('RGBA', (w, asc + desc + pad * 2), (0, 0, 0, 0))
    draw_text(ImageDraw.Draw(im), (pad, pad), text, f, fill, track)
    return im


def rrect(size, r, fill, shadow=0):
    w, h = size; s = shadow
    im = Image.new('RGBA', (w + s * 4, h + s * 4), (0, 0, 0, 0))
    if s:
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((s * 2, s * 2 + s // 2, s * 2 + w, s * 2 + h + s // 2), r, fill=(0, 0, 0, 46))
        im = sh.filter(ImageFilter.GaussianBlur(s))
    ImageDraw.Draw(im).rounded_rectangle((s * 2, s * 2, s * 2 + w, s * 2 + h), r, fill=fill)
    return im, s * 2


# ---------------- timing ----------------
class Clock:
    def __init__(self, words, end):
        self.words, self.end = words, end

    def s(self, i): return float(self.words[i]['s'])

    def e(self, i): return float(self.words[i]['e'])

    def after(self, i):  # start of the next shown word after i (or end)
        for j in range(i + 1, len(self.words)):
            if not self.words[j].get('cut') and self.words[j]['s'] < self.end:
                return float(self.words[j]['s'])
        return self.end


# ---------------- captions ----------------
def caption_groups(words, end, max_words=4, max_chars=22):
    groups, cur = [], []
    for i, w in enumerate(words):
        if w.get('cut') or w['s'] >= end or not clean(w['t']): continue
        if cur:
            prev = words[cur[-1]]
            chars = sum(len(clean(words[k]['t'])) + 1 for k in cur) + len(clean(w['t']))
            if (len(cur) >= max_words or w['s'] - prev['e'] > 0.35 or re.search(r'[.?!,]$', prev['t'].strip())
                    or chars > max_chars):
                groups.append(cur); cur = []
        cur.append(i)
    if cur: groups.append(cur)
    return groups


class Captions:
    def __init__(self, job, words, clk):
        cfg = job.get('cap') or {}
        self.size = int(cfg.get('size', 50)); self.cy = float(cfg.get('cy', 0.70)) * H
        self.f = F(self.size, 800); self.track = 1.5
        self.words, self.clk = words, clk
        self.color = {}
        for p in job.get('pills') or []:
            for k in range(p['w'], p.get('we', p['w']) + 1): self.color[k] = p.get('c', 'blue')
        self.groups = caption_groups(words, clk.end, int(cfg.get('n', 4)))
        self.spans = []
        for gi, g in enumerate(self.groups):
            a = clk.s(g[0])
            b = clk.s(self.groups[gi + 1][0]) if gi + 1 < len(self.groups) else clk.end
            b = min(b, clk.e(g[-1]) + 0.7)
            self.spans.append((a, b))
        self.cache = {}

    def frame(self, t):
        for gi, (a, b) in enumerate(self.spans):
            if a <= t < b:
                g = self.groups[gi]
                n = sum(1 for k in g if self.clk.s(k) <= t)
                p = min(1.0, (t - self.clk.s(g[n - 1])) / 0.12) if n else 1.0
                key = (gi, n, round(p, 1))
                if key not in self.cache:
                    if len(self.cache) > 400: self.cache.clear()
                    self.cache[key] = self.draw(g, n, p)
                return self.cache[key]
        return None

    def draw(self, g, n, p):
        f, tr = self.f, self.track
        toks = [(k, clean(self.words[k]['t']).upper(), self.color.get(k)) for k in g]
        sp = f.getlength(' ') * 0.9
        padx, pady = 16, 8
        asc, desc = f.getmetrics()
        lh = asc + desc
        # layout on one or two lines
        widths = [tw(t, f, tr) for _, t, _ in toks]
        lines, cur, cw = [], [], 0
        for i, wd in enumerate(widths):
            add = wd + (sp if cur else 0)
            if cur and cw + add > 900:
                lines.append(cur); cur, cw = [], 0; add = wd
            cur.append(i); cw += add
        lines.append(cur)
        im = Image.new('RGBA', (W, (lh + 24) * len(lines) + 60), (0, 0, 0, 0))
        txt = Image.new('RGBA', im.size, (0, 0, 0, 0))
        d, dt = ImageDraw.Draw(im), ImageDraw.Draw(txt)
        for li, line in enumerate(lines):
            total = sum(widths[i] for i in line) + sp * (len(line) - 1)
            x = (W - total) / 2; y = 30 + li * (lh + 24)
            pos = []
            for i in line:
                pos.append((i, x)); x += widths[i] + sp
            # pills: runs of same colour among visible words
            run = []
            for j, (i, x0) in enumerate(pos + [(None, None)]):
                c = toks[i][2] if i is not None and i < n else None
                if run and (c != run[0][2] or i is None):
                    xa = run[0][1] - padx; xb = run[-1][1] + widths[run[-1][0]] + padx
                    op = 1.0 if run[-1][0] < n - 1 else p
                    col = COL[run[0][2]] + (int(255 * op),)
                    d.rounded_rectangle((xa, y - pady + 4, xb, y + lh + pady - 6), 12, fill=col)
                    run = []
                if c: run.append((i, x0, c))
            for i, x0 in pos:
                if i >= n: continue
                op = 1.0 if i < n - 1 else p
                dy = 0 if i < n - 1 else (1 - ease(p)) * 10
                draw_text(dt, (x0, y + dy), toks[i][1], f, (255, 255, 255, int(255 * op)), tr)
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
        sh.putalpha(Image.alpha_composite(im, txt).getchannel('A').point(lambda v: int(v * 0.55)))
        sh = sh.filter(ImageFilter.GaussianBlur(9))
        out = Image.alpha_composite(sh, im); out = Image.alpha_composite(out, txt)
        return out, 0, int(self.cy - out.size[1] / 2)


# ---------------- side list ----------------
_grad = None


def left_grad():
    global _grad
    if _grad is None:
        g = Image.new('L', (900, 1))
        g.putdata([int(150 * (1 - x / 900) ** 1.6) for x in range(900)])
        g = g.resize((900, H))
        _grad = Image.new('RGBA', (900, H), (0, 0, 0, 0)); _grad.putalpha(g)
    return _grad


class SideList:
    def __init__(self, spec, clk):
        self.a = clk.s(spec['w']) - 0.05; self.b = clk.after(spec['we'])
        self.title = spec.get('title', '')
        self.items = [(clk.s(it['w']) if 'w' in it else self.a + 0.15, it['text'], it.get('c')) for it in spec['items']]
        self.y0 = int(float(spec.get('y', 0.30)) * H)
        self.cache = {}

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        op = min(1.0, (t - self.a) / 0.2, (self.b - t) / 0.18)
        st = tuple(round(min(1.0, max(0.0, (t - ta) / 0.28)), 1) for ta, _, _ in self.items)
        key = (st, round(op, 1))
        if key in self.cache: return self.cache[key]
        im = Image.new('RGBA', (900, H), (0, 0, 0, 0))
        im.alpha_composite(fade(left_grad(), op))
        d = ImageDraw.Draw(im)
        x = 96; y = self.y0
        if self.title:
            draw_text(d, (x, y), self.title.upper(), F(28, 600), (255, 255, 255, int(170 * op)), 4)
            y += 62
        fi = F(60, 800); lh = 84
        top = y; bottom = y
        for (ta, text, c), p in zip(self.items, st):
            if p <= 0: break
            e = ease(p)
            col = COL.get(c, COL['white']) if c else COL['white']
            draw_text(d, (x - 30 * (1 - e), y), text.upper(), fi, col + (int(255 * e * op),), 1)
            bottom = y + lh * e; y += lh
        if bottom > top:
            d.rectangle((x - 34, top + 8, x - 29, bottom - 10), fill=COL['red'] + (int(255 * op),))
        self.cache[key] = (im, 0, 0)
        return self.cache[key]


# ---------------- badge ----------------
class Badge:
    def __init__(self, spec, clk):
        self.a = clk.s(spec['w']); self.b = clk.after(spec['we'])
        self.lines = spec['lines']; self.cx, self.cy = spec.get('x', 0.78) * W, spec.get('y', 0.25) * H

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        lt = t - self.a
        s = back(lt / 0.3) if lt < 0.3 else 1.0
        op = min(1.0, lt / 0.12, (self.b - t) / 0.15)
        R = 118; S = 320
        im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        a0 = -70 + lt * 25; a1 = a0 + 300
        d.arc((S / 2 - R, S / 2 - R, S / 2 + R, S / 2 + R), a0, a1, fill=COL['red'], width=9)
        ang = math.radians(a1); ex, ey = S / 2 + R * math.cos(ang), S / 2 + R * math.sin(ang)
        tx, ty = -math.sin(ang), math.cos(ang)   # tangent (direction of travel)
        nx, ny = math.cos(ang), math.sin(ang)
        d.polygon([(ex + tx * 26, ey + ty * 26), (ex + nx * 18 - tx * 6, ey + ny * 18 - ty * 6), (ex - nx * 18 - tx * 6, ey - ny * 18 - ty * 6)], fill=COL['red'])
        f = F(44, 800); lh = 52
        y = S / 2 - lh * len(self.lines) / 2 - 4
        for ln in self.lines:
            d.text((S / 2 - f.getlength(ln) / 2, y), ln, font=f, fill=(255, 255, 255)); y += lh
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); sh.putalpha(im.getchannel('A').point(lambda v: int(v * 0.5)))
        im = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(8)), im)
        if s != 1.0:
            n = max(2, int(S * s)); im = im.resize((n, n), Image.BICUBIC)
        im = fade(im, op)
        return im, int(self.cx - im.size[0] / 2), int(self.cy - im.size[1] / 2)


# ---------------- full-screen scenes ----------------
_bg = None


def grey_bg():
    global _bg
    if _bg is None:
        sm = Image.new('RGB', (108, 192))
        px = sm.load()
        for y in range(192):
            for x in range(108):
                r = math.hypot((x - 54) / 54, (y - 86) / 110)
                v = 241 - 26 * min(1.0, r) ** 2
                px[x, y] = (int(v), int(v), int(v + 3))
        _bg = sm.resize((W, H), Image.BICUBIC).convert('RGBA')
    return _bg


class Scene:
    """Light-grey explainer: title words blur in on their spoken word, then cards."""

    def __init__(self, spec, clk):
        self.spec, self.clk = spec, clk
        self.a = clk.s(spec['w']) - 0.08; self.b = clk.after(spec['we']) - 0.02
        self.kind = spec['kind']
        self.title = []   # (img, x, y, t)
        y = int(spec.get('title_y', 0.24) * H)
        f = F(int(spec.get('title_size', 78)), 800)
        for line in spec.get('title', []):
            parts = [(text.upper(), clk.s(w) if w is not None else self.a + 0.1, c) for text, w, c in line]
            imgs = [text_img(p[0], f, COL.get(p[2] or 'dark'), 1) for p in parts]
            sp = f.getlength(' ') - 48 + 4
            total = sum(i.size[0] for i in imgs) + sp * (len(imgs) - 1)
            x = (W - total) / 2
            for (text, t0, c), im in zip(parts, imgs):
                self.title.append((im, int(x), y, t0)); x += im.size[0] + sp
            y += int(f.size * 1.12)
        self.body_y = y + 40
        self.cache = {}
        self.build()

    def build(self):
        s, clk = self.spec, self.clk
        self.blocks = []   # (img, x, y, t0, anim)
        if self.kind == 'faq':
            y = self.body_y
            for k, it in enumerate(s['items']):
                card, o = rrect((880, 150), 30, (28, 28, 32, 255), shadow=14)
                d = ImageDraw.Draw(card)
                cx, cy = o + 92, o + 75
                d.ellipse((cx - 44, cy - 44, cx + 44, cy + 44), fill=(255, 255, 255))
                d.polygon([(cx - 13, cy - 21), (cx - 13, cy + 21), (cx + 22, cy)], fill=(28, 28, 32))
                draw_text(d, (o + 170, o + 28), f'FAQ {k + 1:02d}', F(26, 600), COL['muted'], 3)
                d.text((o + 170, o + 62), it['text'], font=F(44, 700), fill=(255, 255, 255))
                self.blocks.append((card, (W - card.size[0]) // 2, y - o, clk.s(it['w']), 'up'))
                y += 176
        elif self.kind == 'rows':
            y = self.body_y
            for it in s['items']:
                card, o = rrect((900, 132), 26, (255, 255, 255, 255), shadow=14)
                d = ImageDraw.Draw(card)
                d.text((o + 44, o + 36), it['text'], font=F(44, 600), fill=COL['dark'])
                pf = F(30, 800); pw = tw(it['pill'], pf, 2) + 44
                d.rounded_rectangle((o + 900 - 36 - pw, o + 38, o + 900 - 36, o + 94), 28, fill=COL[it['c']])
                draw_text(d, (o + 900 - 36 - pw + 22, o + 47), it['pill'], pf, (255, 255, 255), 2)
                self.blocks.append((card, (W - card.size[0]) // 2, y - o, clk.s(it['w']), 'up'))
                y += 156
        elif self.kind == 'choice':
            y = self.body_y + 20
            for k, it in enumerate(s['items']):
                card, o = rrect((430, 300), 34, (255, 255, 255, 255), shadow=16)
                d = ImageDraw.Draw(card)
                col = COL[it.get('c', 'muted')]
                d.rounded_rectangle((o, o, o + 430, o + 300), 34, outline=col, width=6)
                d.ellipse((o + 215 - 40, o + 58, o + 215 + 40, o + 138), fill=col)
                if it.get('c') == 'green':
                    d.line([(o + 195, o + 98), (o + 210, o + 114), (o + 238, o + 82)], fill=(255, 255, 255), width=9, joint='curve')
                else:
                    d.line([(o + 200, o + 98), (o + 230, o + 98)], fill=(255, 255, 255), width=9)
                f = F(46, 800); d.text((o + 215 - f.getlength(it['text']) / 2, o + 172), it['text'], font=f, fill=COL['dark'])
                x = W / 2 - 455 + k * 480
                self.blocks.append((card, int(x - o), y - o, clk.s(it['w']), 'up'))
            if s.get('footer'):
                ft = s['footer']
                fimg = text_img(ft['text'].upper(), F(56, 800), COL[ft.get('c', 'green')], 1)
                self.blocks.append((fimg, (W - fimg.size[0]) // 2, y + 360, clk.s(ft['w']), 'blur'))
        elif self.kind == 'define':
            self.card, self.co = rrect((920, 640), 36, (255, 255, 255, 255), shadow=18)
            self.card_xy = ((W - self.card.size[0]) // 2, int(s.get('card_y', 0.27) * H) - self.co)
            self.type_a = clk.s(s['type_w']) if 'type_w' in s else self.a + 0.25
            self.type_b = self.type_a + float(s.get('type_s', 1.2))
            lines = []
            yy = 250
            for k, it in enumerate(s['items']):
                im = Image.new('RGBA', (840, 70), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
                d.text((0, 6), f'{k + 1}.', font=F(40, 800), fill=COL['blue'])
                d.text((56, 6), it['text'], font=F(40, 600), fill=COL['dark'])
                lines.append((im, yy, clk.s(it['w']))); yy += 96
            self.lines = lines

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        op = min(1.0, (t - self.a) / 0.14, (self.b - t) / 0.12)
        st = []
        for im, x, y, t0 in self.title: st.append(round(min(1, max(0, (t - t0 + 0.05) / 0.3)), 1))
        for b in self.blocks: st.append(round(min(1, max(0, (t - b[3]) / 0.32)), 1))
        if self.kind == 'define':
            n = len(self.spec['term']); k = int(n * min(1, max(0, (t - self.type_a) / (self.type_b - self.type_a))))
            st.append(k); st.append(int(t * 2) % 2 if k >= n else 1)
            st += [round(min(1, max(0, (t - t0) / 0.3)), 1) for _, _, t0 in self.lines]
        key = (tuple(st), round(op, 1))
        if key in self.cache: return self.cache[key]
        im = grey_bg().copy()
        for (img, x, y, t0), p in zip(self.title, st):
            if p > 0: im.alpha_composite(blur_in(img, p), (x, y))
        for b, p in zip(self.blocks, st[len(self.title):]):
            if p <= 0: continue
            img, x, y, t0, anim = b
            if anim == 'up':
                e = ease(p); im.alpha_composite(fade(img, e), (x, int(y + 50 * (1 - e))))
            else:
                im.alpha_composite(blur_in(img, p), (x, y))
        if self.kind == 'define':
            cx, cy = self.card_xy; o = self.co
            card = self.card.copy(); d = ImageDraw.Draw(card)
            k = st[len(self.title) + len(self.blocks)]
            caret = st[len(self.title) + len(self.blocks) + 1]
            term = self.spec['term'][:k]
            f = F(66, 800)
            d.text((o + 64, o + 60), term, font=f, fill=COL['dark'])
            if caret:
                xx = o + 64 + f.getlength(term) + 6
                d.rectangle((xx, o + 74, xx + 5, o + 140), fill=COL['blue'])
            if k >= len(self.spec['term']) and self.spec.get('sub'):
                d.text((o + 64, o + 152), self.spec['sub'], font=F(36, 700, True), fill=COL['muted'])
            for (li, yy, t0), p in zip(self.lines, st[len(self.title) + len(self.blocks) + 2:]):
                if p > 0: card.alpha_composite(blur_in(li, p, 8), (o + 64, o + yy))
            im.alpha_composite(card, (cx, cy))
        im = fade(im, op)
        self.cache = {key: (im, 0, 0)}
        return self.cache[key]

    def sounds(self):
        out = [{'id': SND['whoosh_in'], 't': self.a - 0.12, 'vol': -17, 'len': 1.0, 'name': 'scene in'},
               {'id': SND['whoosh_out'], 't': self.b - 0.2, 'vol': -24, 'len': 1.1, 'name': 'scene out'}]
        for b in self.blocks:
            out.append({'id': SND['click'], 't': b[3], 'vol': -27, 'name': 'card'})
        if self.kind == 'define':
            out.append({'id': SND['typing'], 't': self.type_a, 'vol': -23, 'len': self.type_b - self.type_a + 0.1, 'name': 'typing'})
            for _, _, t0 in self.lines:
                out.append({'id': SND['click'], 't': t0, 'vol': -28, 'name': 'line'})
        return out


# ---------------- assemble ----------------
def build(job, words, end):
    clk = Clock(words, end)
    scenes = [Scene(s, clk) for s in job.get('scenes') or []]
    lists = [SideList(s, clk) for s in job.get('lists') or []]
    badge = [Badge(job['badge'], clk)] if job.get('badge') else []
    caps = Captions(job, words, clk)
    sfx = []
    for sc in scenes: sfx += sc.sounds()
    for l in lists:
        sfx += [{'id': SND['click'], 't': ta, 'vol': -27, 'name': 'list item'} for ta, _, _ in l.items]
    for b in badge: sfx.append({'id': SND['soft_woosh'], 't': b.a - 0.08, 'vol': -22, 'name': 'badge'})
    for p in job.get('pills') or []:
        if p.get('tick', True):
            sfx.append({'id': SND['tick'], 't': clk.s(p['w']), 'vol': -31, 'name': 'pill'})
    sfx += job.get('sfx_extra') or []
    in_scene = lambda t: any(s.a <= t < s.b for s in scenes)
    return scenes, lists, badge, caps, sfx, in_scene, clk


def render_layer(job, words, end, pipe):
    scenes, lists, badge, caps, _, in_scene, clk = build(job, words, end)
    n = int(round(end * FPS))
    blank = bytes(W * H * 4)
    last = None
    for fi in range(n):
        t = fi / FPS
        vis = []
        sc = next((s.frame(t) for s in scenes if s.a <= t < s.b), None)
        if sc: vis.append(sc)
        if not sc or sc[0].getchannel('A').getextrema()[0] < 250:
            for l in lists:
                r = l.frame(t)
                if r: vis.append(r)
            for b in badge:
                r = b.frame(t)
                if r: vis.append(r)
            r = caps.frame(t)
            if r: vis.append(r)
        key = tuple((id(v[0]), v[1], v[2]) for v in vis)
        if key == (last[0] if last else None):
            pipe.write(last[1]); continue
        if not vis:
            b = blank
        else:
            can = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            for img, x, y in vis:
                can.alpha_composite(img, (max(0, x), max(0, y)))
            b = can.tobytes()
        last = (key, b)
        pipe.write(b)


def intervals(job, clk):
    pts = sorted(clk.s(i) for i in job.get('shots') or [])
    iv = []
    for k in range(0, len(pts), 2):
        a = pts[k]; b = pts[k + 1] if k + 1 < len(pts) else clk.end
        iv.append((a, b))
    return iv


def render(job, src, outdir, get_sfx=None):
    words = job['words']
    end = float(job['end'])
    clk = Clock(words, end)
    keep = float(job.get('crop_keep', 0.83))
    fx, fy = job.get('face', [0.5, 0.3])
    z = float(job.get('close_z', 1.18))
    zw = int(math.ceil(W * z / 2) * 2); zh = int(math.ceil(H * z / 2) * 2)
    close = intervals(job, clk)
    en = '+'.join(f'between(t,{a:.3f},{b:.3f})' for a, b in close) or '0'
    grade = job.get('grade', 'eq=contrast=1.08:brightness=-0.03:saturation=0.9:gamma=0.97,'
                             'colorbalance=rs=0.05:bs=-0.05:rm=0.04:bm=-0.04:rh=0.03:bh=-0.03,vignette=angle=0.55')
    sfx = []
    if get_sfx:
        _, _, _, _, specs, _, _ = build(job, words, end)
        sfx = get_sfx(specs, end)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostats', '-t', f'{end:.3f}', '-i', src,
           '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0']
    for s in sfx: cmd += ['-i', s['wav']]
    fc = [f"[0:v]fps={FPS},crop=w='trunc(ih*{keep}*9/16/2)*2':h='trunc(ih*{keep}/2)*2':x='(iw-ow)/2':y=0,setsar=1,split=2[s1][s2]",
          f"[s1]scale={W}:{H}:flags=lanczos[wide]",
          f"[s2]scale={zw}:{zh}:flags=lanczos,crop={W}:{H}:{int((zw - W) * fx)}:{int((zh - H) * fy)}[close]",
          f"[wide][close]overlay=0:0:enable='{en}',{grade},format=yuv420p[base]",
          "[1:v]format=rgba[lay]",
          f"[base][lay]overlay=0:0:format=auto,fade=t=out:st={end - 0.4:.3f}:d=0.4,format=yuv420p[vout]",
          f"[0:a]aresample=48000,acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80[voice]"]
    mix = '[voice]'
    for k, s in enumerate(sfx):
        ms = int(s['t'] * 1000)
        fc.append(f"[{k + 2}:a]aresample=48000,adelay={ms}|{ms}[x{k}]"); mix += f'[x{k}]'
    fc.append(f"{mix}amix=inputs={len(sfx) + 1}:normalize=0:duration=first,loudnorm=I=-14:TP=-1.2:LRA=9,aresample=48000,afade=t=out:st={end - 0.4:.3f}:d=0.4[af]")
    script = os.path.join(WORK, 'andres_filter.txt'); os.makedirs(WORK, exist_ok=True)
    open(script, 'w').write(';\n'.join(fc))
    final = os.path.join(outdir, 'final.mp4')
    cmd += ['-filter_complex_script', script, '-map', '[vout]', '-map', '[af]', '-t', f'{end:.3f}',
            '-c:v', 'libx264', '-preset', job.get('preset', 'medium'), '-crf', str(job.get('crf', 18)), '-pix_fmt', 'yuv420p',
            '-r', str(FPS), '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', final]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        render_layer(job, words, end, p.stdin)
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError('ffmpeg failed')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', 'scale=540:960', '-c:v', 'libx264', '-preset', 'veryfast',
                    '-crf', '30', '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', os.path.join(outdir, 'preview.mp4')], check=True)
    return {'final_s': end, 'sfx': len(sfx), 'close': close, 'final_mb': round(os.path.getsize(final) / 1048576, 1)}


def sfx_cloud(specs, end):
    import fx
    job = {'sfx': [s for s in specs if s['t'] < end - 0.1]}
    return fx.prep_sfx(job, [], [], lambda t, segs: t, end)
