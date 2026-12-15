"""16:9 YouTube talking-head edit in the Andres Contreras-Grassi style (landscape version of andres.py).

Framing per the reference: hard punch-ins (~1.2x on the face) on emphasis, slow push-ins on longer
stretches, a quick zoom + blur whip into full-screen graphics. Captions: small bold uppercase line that
builds word by word, key phrase underneath in separate coloured pills (blue / red / yellow, green rare),
placed left, right or bottom-centre around the speaker. Left keyword list with a red line, red circular
arrow badge, light-grey full-screen scenes with a faint grid and a slow camera push.

job (step "andres2"): like andres.py plus
  keep (share of source kept from the top, hides burned captions), face [x, y] (0..1 of the kept frame)
  shots [{w, mode: wide|punch|push}]   framing from that word on
  pills [{w, we, c}]  c = blue|red|yellow|green ; captions break after a pill phrase
  sides {group_index: l|r|c} optional overrides ; music {drive|url, vol}
"""
import json, math, os, re, subprocess
from PIL import Image, ImageDraw, ImageFilter
from andres import F, ease, back, tw, draw_text, clean, fade, blur_in, text_img, Clock, SND

FPS = 30
W, H = 1920, 1080
WORK = os.environ.get('WORK', '/tmp/reel')
COL = {'blue': (47, 112, 246), 'red': (232, 58, 58), 'yellow': (255, 208, 47), 'green': (36, 190, 96),
       'white': (255, 255, 255), 'dark': (30, 30, 34), 'muted': (130, 130, 140), 'line': (47, 112, 246)}
PILL_TEXT = {'yellow': (24, 24, 28)}


def shadowed(im, op=0.55, r=8):
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
    sh.putalpha(im.getchannel('A').point(lambda v: int(v * op)))
    return Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(r)), im)


# ---------------- captions ----------------
class Captions:
    SMALL, BIG = 40, 74
    PADX, PADY, GAP = 20, 6, 20

    def __init__(self, job, words, clk, busy):
        self.words, self.clk = words, clk
        self.color = {}
        for p in job.get('pills') or []:
            for k in range(p['w'], p.get('we', p['w']) + 1): self.color[k] = p.get('c', 'blue')
        groups, cur = [], []
        for i, w in enumerate(words):
            if w.get('cut') or w['s'] >= clk.end or not clean(w['t']): continue
            if cur:
                prev = words[cur[-1]]
                pc, c = self.color.get(cur[-1]), self.color.get(i)
                smalls = [k for k in cur if k not in self.color]
                chars = sum(len(clean(words[k]['t'])) + 1 for k in smalls)
                brk = (w['s'] - prev['e'] > 0.45 or re.search(r'[.?!]$', prev['t'].strip())
                       or (pc and pc != c)                                  # a pill phrase ends the group
                       or (c and not pc and len(smalls) >= 4)
                       or (not c and (len(smalls) >= 7 or chars > 34))
                       or (not c and re.search(r',$', prev['t'].strip()) and len(cur) >= 4))
                if brk: groups.append(cur); cur = []
            cur.append(i)
        if cur: groups.append(cur)
        self.groups = groups
        self.spans, self.place = [], []
        side = 'l'
        ov = {int(k): v for k, v in (job.get('sides') or {}).items()}
        for gi, g in enumerate(groups):
            a = clk.s(g[0])
            b = clk.s(groups[gi + 1][0]) if gi + 1 < len(groups) else clk.end
            b = min(b, clk.e(g[-1]) + 1.1)
            self.spans.append((a, b))
            has_big = any(k in self.color for k in g)
            if gi in ov: pl = ov[gi]
            elif has_big:
                pl = side; side = 'r' if side == 'l' else 'l'
                if pl == 'l' and busy(a, b): pl = 'r'
            else: pl = 'c'
            self.place.append(pl)
        # side groups stay up at least ~2 s after their key word (bottom captions keep running underneath)
        for gi, g in enumerate(groups):
            if self.place[gi] == 'c': continue
            a, b = self.spans[gi]
            nxt = next((self.spans[j][0] for j in range(gi + 1, len(groups)) if self.place[j] != 'c'), clk.end)
            self.spans[gi] = (a, max(b, min(clk.e(g[-1]) + 2.2, nxt - 0.2, clk.end)))
        self.cache = {}

    def frames(self, t):
        out = []
        for gi, (a, b) in enumerate(self.spans):
            if a <= t < b:
                g = self.groups[gi]
                n = sum(1 for k in g if self.clk.s(k) <= t)
                if not n: continue
                p = min(1.0, (t - self.clk.s(g[n - 1])) / 0.32)
                key = (gi, n, round(p, 2))
                if key not in self.cache:
                    if len(self.cache) > 300: self.cache.clear()
                    self.cache[key] = self.draw(gi, g, n, p)
                im, x, y = self.cache[key]
                fo = min(1.0, (b - t) / 0.3)
                if fo < 1.0: im = fade(im, ease(fo))
                out.append((im, x, y))
        return out

    def pill(self, text, c):
        f = F(self.BIG, 800)
        w = int(tw(text, f, 1)); asc, desc = f.getmetrics()
        im = Image.new('RGBA', (w + self.PADX * 2, self.BIG + self.PADY * 2 + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, im.size[0] - 1, im.size[1] - 1), 12, fill=COL[c])
        top = (im.size[1] - (asc + desc)) / 2 + 2
        draw_text(d, (self.PADX, top), text, f, PILL_TEXT.get(c, (255, 255, 255)), 1)
        return im

    def draw(self, gi, g, n, p):
        place = self.place[gi]
        fs = F(self.SMALL, 800)
        small = [k for k in g if k not in self.color]
        big = [k for k in g if k in self.color]
        maxw = 1250 if place == 'c' else 600
        # small words -> lines
        sp = fs.getlength(' ')
        lines, cur, cw = [], [], 0
        for k in small:
            wd = tw(clean(self.words[k]['t']).upper(), fs, 1)
            if cur and cw + sp + wd > maxw: lines.append(cur); cur, cw = [], 0
            cw += (sp if cur else 0) + wd; cur.append((k, wd))
        if cur: lines.append(cur)
        pills = [(k, self.pill(clean(self.words[k]['t']).upper(), self.color[k])) for k in big]
        prow, cur_r, rw = [], [], 0          # pill rows (wrap so side captions stay in their column)
        for k, im in pills:
            if cur_r and rw + self.GAP + im.size[0] > max(maxw, im.size[0]): prow.append(cur_r); cur_r, rw = [], 0
            rw += (self.GAP if cur_r else 0) + im.size[0]; cur_r.append((k, im))
        if cur_r: prow.append(cur_r)
        lh = int(self.SMALL * 1.34)
        ph = pills[0][1].size[1] if pills else 0
        block_h = len(lines) * lh + (len(prow) * (ph + 14) + 6 if pills else 0)
        bw = max([sum(wd for _, wd in ln) + sp * (len(ln) - 1) for ln in lines] + [sum(im.size[0] for _, im in r) + self.GAP * (len(r) - 1) for r in prow] + [1])
        cv = Image.new('RGBA', (int(bw) + 80, block_h + 80), (0, 0, 0, 0))
        txt = Image.new('RGBA', cv.size, (0, 0, 0, 0))
        dt = ImageDraw.Draw(txt)

        def x_for(width):
            if place == 'l': return 40
            if place == 'r': return cv.size[0] - 40 - width
            return (cv.size[0] - width) / 2
        y = 40
        order = {k: i for i, k in enumerate(g)}
        for ln in lines:
            width = sum(wd for _, wd in ln) + sp * (len(ln) - 1)
            x = x_for(width)
            for k, wd in ln:
                i = order[k]
                if i < n:
                    op = 1.0 if i < n - 1 else ease(p * 1.6)
                    dy = 0 if i < n - 1 else (1 - ease(p * 1.6)) * 10
                    draw_text(dt, (x, y + dy), clean(self.words[k]['t']).upper(), fs, (255, 255, 255, int(255 * op)), 1)
                x += wd + sp
            y += lh
        out = shadowed(txt)
        if pills:
            y += 16
            for r in prow:
                width = sum(im.size[0] for _, im in r) + self.GAP * (len(r) - 1)
                x = x_for(width)
                for k, im in r:
                    i = order[k]
                    if i < n:
                        q = 1.0 if i < n - 1 else p
                        s = back(q) * 0.25 + 0.75 if q < 1 else 1.0
                        pim = im if s == 1.0 else im.resize((max(2, int(im.size[0] * s)), max(2, int(im.size[1] * s))), Image.BICUBIC)
                        pim = fade(shadowed(pim, 0.35, 10), min(1.0, q * 3))
                        out.alpha_composite(pim, (int(x + (im.size[0] - pim.size[0]) / 2), int(y + (im.size[1] - pim.size[1]) / 2)))
                    x += im.size[0] + self.GAP
                y += ph + 14
        # side columns sit beside the speaker (outer ~28% of the frame), never over the face
        if place == 'l': px, py = 120 - 40, int(0.64 * H - out.size[1] / 2)
        elif place == 'r': px, py = W - 120 - out.size[0] + 40, int(0.64 * H - out.size[1] / 2)
        else: px, py = (W - out.size[0]) // 2, int(0.915 * H - out.size[1] + 40)
        return out, px, py


# ---------------- left list ----------------
_grad = None


def left_grad():
    global _grad
    if _grad is None:
        g = Image.new('L', (1000, 1)); g.putdata([int(165 * (1 - x / 1000) ** 1.7) for x in range(1000)])
        _grad = Image.new('RGBA', (1000, H), (0, 0, 0, 0)); _grad.putalpha(g.resize((1000, H)))
    return _grad


class SideList:
    def __init__(self, spec, clk):
        self.a = clk.s(spec['w']) - 0.05; self.b = clk.after(spec['we']) + float(spec.get('hold', 0.5))
        self.title = spec.get('title', '')
        self.items = [(clk.s(it['w']), it['text'], it.get('c'), it.get('sub')) for it in spec['items']]
        self.cache = {}

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        op = ease(min(1.0, (t - self.a) / 0.25, (self.b - t) / 0.35))
        st = tuple(round(min(1.0, max(0.0, (t - ta) / 0.6)), 2) for ta, *_ in self.items)
        key = (st, round(op, 1))
        if key in self.cache: return self.cache[key]
        im = Image.new('RGBA', (1000, H), (0, 0, 0, 0))
        im.alpha_composite(fade(left_grad(), op))
        txt = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(txt)
        x = 130; y = 270
        if self.title:
            draw_text(d, (x, y), self.title.upper(), F(26, 600), (255, 255, 255, int(175 * op)), 5); y += 64
        top = y; bottom = y
        fi, fsub = F(48, 800), F(27, 500)
        for (ta, text, c, sub), p in zip(self.items, st):
            if p <= 0: break
            e = ease(p); dx = -24 * (1 - e)
            col = COL[c] if c else COL['white']
            draw_text(d, (x + dx, y), text.upper(), fi, col + (int(255 * e * op),), 1)
            y += 60
            if sub:
                d.text((x + 2 + dx, y - 2), sub, font=fsub, fill=(255, 255, 255, int(220 * e * op))); y += 38
            y += 22
            bottom = top + (y - top - 22) * 1.0 if p >= 1 else bottom + (y - 22 - bottom) * e
        if bottom - 6 > top + 10:
            d.rectangle((x - 30, top + 10, x - 25, bottom - 6), fill=COL['red'] + (int(255 * op),))
        im.alpha_composite(shadowed(txt, 0.45, 6))
        self.cache[key] = (im, 0, 0)
        return self.cache[key]


# ---------------- badge ----------------
class Badge:
    def __init__(self, spec, clk):
        self.a = clk.s(spec['w']); self.b = clk.after(spec['we']) + 0.4
        self.lines = spec['lines']; self.cx, self.cy = spec.get('x', 0.17) * W, spec.get('y', 0.5) * H

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        lt = t - self.a
        s = 0.7 + 0.3 * back(lt / 0.3) if lt < 0.3 else 1.0
        op = ease(min(1.0, lt / 0.15, (self.b - t) / 0.3))
        S, R = 360, 128
        im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        rot = lt * 40
        for k in range(2):  # two arcs, each ending in an arrowhead (circular arrows)
            a0 = rot + k * 180 + 18; a1 = a0 + 140
            d.arc((S / 2 - R, S / 2 - R, S / 2 + R, S / 2 + R), a0, a1, fill=COL['red'], width=10)
            ang = math.radians(a1); ex, ey = S / 2 + R * math.cos(ang), S / 2 + R * math.sin(ang)
            tx, ty = -math.sin(ang), math.cos(ang); nx, ny = math.cos(ang), math.sin(ang)
            d.polygon([(ex + tx * 24, ey + ty * 24), (ex + nx * 17 - tx * 4, ey + ny * 17 - ty * 4), (ex - nx * 17 - tx * 4, ey - ny * 17 - ty * 4)], fill=COL['red'])
        f = F(40, 800); lh = 48
        y = S / 2 - lh * len(self.lines) / 2
        for ln in self.lines:
            draw_text(d, (S / 2 - tw(ln, f, 1) / 2, y), ln, f, (255, 255, 255), 1); y += lh
        im = shadowed(im, 0.5, 8)
        if s != 1.0:
            n = max(2, int(S * s)); im = im.resize((n, n), Image.BICUBIC)
        return fade(im, op), int(self.cx - im.size[0] / 2), int(self.cy - im.size[1] / 2)


# ---------------- scenes ----------------
_bg = None


def grid_bg():
    global _bg
    if _bg is None:
        sm = Image.new('RGB', (192, 108)); px = sm.load()
        for y in range(108):
            for x in range(192):
                r = math.hypot((x - 96) / 110, (y - 50) / 70)
                v = 242 - 24 * min(1.0, r) ** 2
                px[x, y] = (int(v), int(v), int(v + 2))
        bg = sm.resize((W, H), Image.BICUBIC).convert('RGBA')
        gl = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(gl)
        for x in range(0, W, 80): d.line([(x, 0), (x, H)], fill=(0, 0, 0, 9), width=1)
        for y in range(20, H, 80): d.line([(0, y), (W, y)], fill=(0, 0, 0, 9), width=1)
        _bg = Image.alpha_composite(bg, gl)
    return _bg


def rich(d, xy, parts, f, track=0):
    """parts: [(text, colour)] drawn in a row"""
    x, y = xy
    for text, c in parts:
        draw_text(d, (x, y), text, f, c, track); x += tw(text, f, track)
    return x


def colour_words(text, keys):
    out = []
    for wd in text.split(' '):
        c = COL.get(keys.get(wd.strip('?,.').lower()), COL['dark']) if keys else COL['dark']
        out.append((wd + ' ', c))
    return out


class Scene:
    def __init__(self, spec, clk):
        self.spec, self.clk, self.kind = spec, clk, spec['kind']
        self.a = clk.s(spec['w']) - 0.1; self.b = clk.after(spec['we']) - 0.02
        self.cache = {}
        if self.kind == 'stack':
            self.items = []
            starts = [clk.s(it['w']) for it in spec['items']] + [self.b]
            for k, it in enumerate(spec['items']):
                t0 = starts[k]; t1 = min(starts[k + 1], t0 + float(it.get('type_s', 0.9)))
                self.items.append((it, t0, max(t0 + 0.2, t1)))
        if self.kind == 'define':
            self.type_a = clk.s(spec['type_w']); self.type_b = self.type_a + float(spec.get('type_s', 1.1))
            self.lines = [(it['text'], clk.s(it['w'])) for it in spec['items']]
        if self.kind == 'timeline':
            self.nodes = [(it, clk.s(it['w'])) for it in spec['items']]
            self.pts = self.curve()
        if self.kind == 'choice':
            self.title = [(text.upper(), clk.s(w), c) for line in spec['title'] for text, w, c in line]
            self.title_lines = [[(text.upper(), clk.s(w), c) for text, w, c in line] for line in spec['title']]
            self.cards = [(it, clk.s(it['w'])) for it in spec['items']]
            self.footer = (spec['footer'], clk.s(spec['footer']['w'])) if spec.get('footer') else None

    # state -> cached still; camera move applied per frame
    def state(self, t):
        if self.kind == 'stack':
            return tuple(round(min(1, max(0, (t - t0) / (t1 - t0))), 2) for _, t0, t1 in self.items) + \
                   tuple(round(min(1, max(0, (t - t0) / 0.75)), 2) for _, t0, _ in self.items)
        if self.kind == 'define':
            n = len(self.spec['term']); k = int(n * min(1, max(0, (t - self.type_a) / (self.type_b - self.type_a))))
            return (k, int(t * 2.2) % 2 if k >= n else 1) + tuple(round(min(1, max(0, (t - t0) / 0.55)), 2) for _, t0 in self.lines)
        if self.kind == 'timeline':
            n = len(self.nodes)
            reached = sum(1 for _, t0 in self.nodes if t0 <= t)
            # line draws from the previous node to the newest one over 0.6 s
            seg = 0.0
            if reached:
                seg = min(1.0, (t - self.nodes[reached - 1][1]) / 0.9)
            return (reached, round(_io(seg), 2)) + tuple(round(min(1, max(0, (t - t0 - 0.6) / 0.6)), 2) for _, t0 in self.nodes)
        if self.kind == 'choice':
            return tuple(round(min(1, max(0, (t - t0 + 0.05) / 0.5)), 2) for _, t0, _ in self.title) + \
                   tuple(round(min(1, max(0, (t - t0) / 0.7)), 2) for _, t0 in self.cards) + \
                   ((round(min(1, max(0, (t - self.footer[1]) / 0.55)), 2),) if self.footer else ())
        return ()

    def still(self, st):
        im = grid_bg().copy()
        getattr(self, 'draw_' + self.kind)(im, st)
        return im

    def draw_stack(self, im, st):
        s = self.spec; n = len(self.items)
        prog, app = st[:n], st[n:]
        d = ImageDraw.Draw(im)
        lab = s.get('label', '').upper(); fl = F(28, 600)
        draw_text(d, (W / 2 - tw(lab, fl, 6) / 2, 200), lab, fl, (120, 120, 130), 6)
        shown = [k for k in range(n) if app[k] > 0]
        if not shown: return
        active = shown[-1]
        bw, bh, gap = 1180, 104, 36
        f = F(40, 600); fn = F(40, 800)
        keys = {k.lower(): v for k, v in (s.get('keys') or {}).items()}
        # newest on top, older ones step down and recede
        e_new = ease(app[active])
        for rank, k in reversed(list(enumerate(reversed(shown)))):   # draw oldest first, newest on top
            it = self.items[k][0]
            e = ease(app[k])
            depth = rank if rank == 0 else rank - 1 + e_new
            scale = 1.0 - 0.04 * depth - (0.03 * (1 - e) if rank == 0 else 0)
            w_ = int(bw * scale); h_ = int(bh * scale)
            y = 340 + depth * (bh + gap) + (int(-50 * (1 - e)) if rank == 0 else 0)
            x = (W - w_) // 2
            card = Image.new('RGBA', (w_ + 40, h_ + 40), (0, 0, 0, 0))
            sh = Image.new('RGBA', card.size, (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle((20, 26, 20 + w_, 26 + h_), 8, fill=(0, 0, 0, 40))
            card = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)), card)
            cd = ImageDraw.Draw(card)
            act = (k == active)
            cd.rounded_rectangle((20, 20, 20 + w_, 20 + h_), 8, fill=(255, 255, 255), outline=COL['blue'] if act else (226, 226, 232), width=4 if act else 2)
            txt = it['text']
            words = txt.split(' ')
            nshow = max(1, int(round(len(words) * prog[k]))) if prog[k] > 0 else 0
            ty = 20 + (h_ - 48) / 2
            numc = COL['blue'] if act else (150, 150, 160)
            cd.text((20 + 44, ty), str(k + 1), font=fn, fill=numc)
            parts = colour_words(' '.join(words[:nshow]), keys)
            if not act: parts = [(p, (110, 110, 120) if c == COL['dark'] else c) for p, c in parts]
            rich(cd, (20 + 110, ty), parts, f)
            im.alpha_composite(fade(card, (e if rank == 0 else 1.0) * (1.0 - 0.12 * depth)), (int(x - 20), int(y - 20)))

    def curve(self):
        """smooth rising path through the node positions (Catmull-Rom), as a dense point list per segment"""
        n = len(self.spec['items'])
        xs = [290 + k * (1340 / max(1, n - 1)) for k in range(n)]
        ys = [770 - (k / max(1, n - 1)) ** 1.5 * 470 for k in range(n)]
        P = [(xs[0] - 260, ys[0] + 40)] + list(zip(xs, ys)) + [(xs[-1] + 200, ys[-1] - 90)]
        segs = []
        for i in range(-1, n):          # segment i: from node i to node i+1 (i=-1: lead-in from the left edge)
            p0, p1, p2, p3 = P[max(0, i)], P[i + 1], P[i + 2] if i + 2 < len(P) else P[-1], P[i + 3] if i + 3 < len(P) else P[-1]
            pts = []
            for k in range(41):
                u = k / 40
                pts.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * u + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * u * u
                                       + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * u ** 3) for j in (0, 1)))
            segs.append(pts)
        return {'nodes': list(zip(xs, ys)), 'segs': segs}

    def draw_timeline(self, im, st):
        s = self.spec; n = len(self.nodes)
        reached, seg = st[0], st[1]; pops = st[2:]
        d = ImageDraw.Draw(im)
        lab = s.get('label', '').upper(); fl = F(28, 600)
        draw_text(d, (W / 2 - tw(lab, fl, 6) / 2, 110), lab, fl, (120, 120, 130), 6)
        segs = self.pts['segs']; nodes = self.pts['nodes']
        line = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(line)
        # faint full path, then the drawn part in blue
        for pts in segs[:n]: ld.line(pts, fill=(47, 112, 246, 40), width=6, joint='curve')
        drawn = []
        for i in range(reached):
            pts = segs[i]
            if i == reached - 1: pts = pts[:max(2, int(len(pts) * seg))]
            drawn += pts
        if len(drawn) > 1: ld.line(drawn, fill=COL['blue'] + (255,), width=7, joint='curve')
        im.alpha_composite(line)
        fn, ft, fs = F(54, 800), F(38, 700), F(27, 500)
        for k, ((it, _), (x, y), p) in enumerate(zip(self.nodes, nodes, pops)):
            done = k < reached and (k < reached - 1 or seg >= 0.999)
            r = 22
            if done:
                e = back(p) if p < 1 else 1.0
                rr = r * (0.6 + 0.4 * e)
                d.ellipse((x - rr - 8, y - rr - 8, x + rr + 8, y + rr + 8), fill=(47, 112, 246, 45))
                d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=(255, 255, 255), outline=COL['blue'], width=6)
            else:
                d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(205, 208, 218))
            if done and p > 0:
                lab_img = Image.new('RGBA', (440, 200), (0, 0, 0, 0)); li = ImageDraw.Draw(lab_img)
                num = it.get('num', f'{k + 1:02d}')
                draw_text(li, (220 - tw(num, fn, 1) / 2, 0), num, fn, COL['blue'], 1)
                tt = it['text']; draw_text(li, (220 - tw(tt, ft, 0) / 2, 76), tt, ft, COL['dark'])
                if it.get('sub'): li.text((220 - fs.getlength(it['sub']) / 2, 130), it['sub'], font=fs, fill=COL['muted'])
                im.alpha_composite(blur_in(lab_img, p, 8), (int(x - 220), int(y + 46)))

    def draw_define(self, im, st):
        s = self.spec
        k, caret = st[0], st[1]; ls = st[2:]
        cw, ch = 1160, 560
        card = Image.new('RGBA', (cw + 80, ch + 80), (0, 0, 0, 0))
        sh = Image.new('RGBA', card.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((40, 52, 40 + cw, 52 + ch), 28, fill=(0, 0, 0, 46))
        card = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)), card)
        d = ImageDraw.Draw(card)
        d.rounded_rectangle((40, 40, 40 + cw, 40 + ch), 28, fill=(255, 255, 255))
        ft = F(72, 800); term = s['term'][:k]
        d.text((110, 100), term, font=ft, fill=COL['dark'])
        if caret:
            xx = 110 + ft.getlength(term) + 8; d.rectangle((xx, 116, xx + 6, 190), fill=COL['blue'])
        if k >= len(s['term']) and s.get('sub'):
            d.text((112, 202), s['sub'], font=F(34, 700, True), fill=COL['muted'])
        d.line([(110, 268), (40 + cw - 70, 268)], fill=(232, 232, 238), width=2)
        y = 300
        for (text, _), p in zip(self.lines, ls):
            if p > 0:
                li = Image.new('RGBA', (cw - 100, 76), (0, 0, 0, 0)); ld = ImageDraw.Draw(li)
                ld.text((0, 10), f'{self.lines.index((text, _)) + 1}.', font=F(40, 800), fill=COL['blue'])
                ld.text((62, 10), text, font=F(40, 600), fill=COL['dark'])
                card.alpha_composite(blur_in(li, p, 8), (110, y))
            y += 72
        im.alpha_composite(card, ((W - card.size[0]) // 2, (H - card.size[1]) // 2 + 10))

    def draw_choice(self, im, st):
        nt = len(self.title); tp = st[:nt]; cp = st[nt:nt + len(self.cards)]; fp = st[nt + len(self.cards):]
        f = F(int(self.spec.get('title_size', 76)), 800)
        y = 160; i = 0
        for line in self.title_lines:
            imgs = [text_img(text, f, COL.get(c or 'dark'), 1) for text, _, c in line]
            sp = f.getlength(' ') - 48
            total = sum(x.size[0] for x in imgs) + sp * (len(imgs) - 1); x = (W - total) / 2
            for img in imgs:
                if tp[i] > 0: im.alpha_composite(blur_in(img, tp[i]), (int(x), y))
                x += img.size[0] + sp; i += 1
            y += int(f.size * 1.18)
        cw, ch, gap = 460, 300, 80
        x0 = (W - (cw * 2 + gap)) / 2; y0 = y + 80
        for k, ((it, _), p) in enumerate(zip(self.cards, cp)):
            if p <= 0: continue
            card = Image.new('RGBA', (cw + 60, ch + 60), (0, 0, 0, 0))
            sh = Image.new('RGBA', card.size, (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle((30, 40, 30 + cw, 40 + ch), 30, fill=(0, 0, 0, 40))
            card = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)), card)
            d = ImageDraw.Draw(card)
            col = COL[it.get('c', 'muted')]
            d.rounded_rectangle((30, 30, 30 + cw, 30 + ch), 30, fill=(255, 255, 255), outline=col, width=5)
            cx = 30 + cw / 2
            d.ellipse((cx - 44, 30 + 62, cx + 44, 30 + 150), fill=col)
            if it.get('c') in ('green', 'blue'):
                d.line([(cx - 20, 30 + 106), (cx - 4, 30 + 122), (cx + 24, 30 + 90)], fill=(255, 255, 255), width=10, joint='curve')
            else:
                d.line([(cx - 18, 30 + 106), (cx + 18, 30 + 106)], fill=(255, 255, 255), width=10)
            fl = F(46, 800); draw_text(d, (cx - tw(it['text'], fl, 1) / 2, 30 + 196), it['text'], fl, COL['dark'], 1)
            e = ease(p)
            im.alpha_composite(fade(card, e), (int(x0 + k * (cw + gap) - 30), int(y0 - 30 + 40 * (1 - e))))
        if self.footer and fp and fp[0] > 0:
            ft = self.footer[0]
            img = text_img(ft['text'].upper(), F(52, 800), COL[ft.get('c', 'blue')], 1)
            im.alpha_composite(blur_in(img, fp[0]), ((W - img.size[0]) // 2, int(y0 + ch + 56)))

    def frame(self, t):
        if not (self.a <= t < self.b): return None
        st = self.state(t)
        if st not in self.cache:
            self.cache = {st: self.still(st)}
        im = self.cache[st]
        # camera: slow push across the scene + zoom/blur in at the start, blur out at the end
        dur = self.b - self.a; lt = t - self.a
        z = 1.0 + 0.045 * (lt / dur)
        pin = min(1.0, lt / 0.5); pout = min(1.0, (self.b - t) / 0.35)
        z *= 1.0 + 0.10 * (1 - ease(pin))
        bw, bh = W / z, H / z
        out = im.resize((W, H), Image.BICUBIC, box=((W - bw) / 2, (H - bh) / 2, (W + bw) / 2, (H + bh) / 2))
        blur = 14 * (1 - ease(pin)) + 10 * (1 - pout)
        if blur > 0.5: out = out.filter(ImageFilter.GaussianBlur(blur))
        op = ease(min(1.0, lt / 0.22, pout * 1.4))
        return fade(out, op), 0, 0

    def sounds(self):
        out = [{'id': SND['whoosh_in'], 't': self.a - 0.1, 'vol': -15, 'len': 1.0, 'name': 'scene in'},
               {'id': SND['whoosh_out'], 't': self.b - 0.18, 'vol': -22, 'len': 1.1, 'name': 'scene out'}]
        if self.kind == 'stack':
            out += [{'id': SND['click'], 't': t0, 'vol': -24, 'name': 'tier'} for _, t0, _ in self.items]
        if self.kind == 'define':
            out.append({'id': SND['typing'], 't': self.type_a, 'vol': -22, 'len': self.type_b - self.type_a + 0.1, 'name': 'typing'})
            out += [{'id': SND['click'], 't': t0, 'vol': -26, 'name': 'line'} for _, t0 in self.lines]
        if self.kind == 'timeline':
            out += [{'id': SND['soft_woosh'], 't': t0, 'vol': -25, 'name': 'line draw'} for _, t0 in self.nodes]
            out += [{'id': SND['click'], 't': t0 + 0.4, 'vol': -24, 'name': 'node'} for _, t0 in self.nodes]
        if self.kind == 'choice':
            out += [{'id': SND['click'], 't': t0, 'vol': -23, 'name': 'card'} for _, t0 in self.cards]
            if self.footer: out.append({'id': SND['soft_woosh'], 't': self.footer[1] - 0.05, 'vol': -22, 'name': 'footer'})
        return out


# ---------------- framing ----------------
def framing(job, clk):
    """list of (a, b, mode)"""
    pts = [(clk.s(s['w']), s['mode']) for s in job.get('shots') or []]
    pts.sort()
    if not pts or pts[0][0] > 0.01: pts.insert(0, (0.0, 'wide'))
    out = []
    for k, (a, m) in enumerate(pts):
        b = pts[k + 1][0] if k + 1 < len(pts) else clk.end
        out.append((a, b, m))
    return out


def _io(p):
    p = max(0.0, min(1.0, p)); return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def _level(m, p, zp):
    if m == 'punch': return zp + 0.025 * p
    if m == 'tight': return 1.28 + 0.02 * p
    if m == 'push': return 1.0 + 0.08 * _io(p)
    return 1.0 + 0.015 * p


def zoom_at(t, shots, zp, cuts=()):
    """Smooth, eased zoom between framing levels (never a hard jump)."""
    prev_end = 1.0
    for a, b, m in shots:
        if a <= t < b:
            p = (t - a) / max(0.1, b - a)
            z = _level(m, p, zp)
            D = min(1.8, 0.6 * (b - a))
            if t - a < D and not any(a - 0.8 <= c <= a + 0.4 for c in cuts):
                w = _io((t - a) / D); z = prev_end * (1 - w) + z * w
            return z
        prev_end = _level(m, 1.0, zp)
    return prev_end


def build(job, words, end):
    clk = Clock(words, end)
    scenes = [Scene(s, clk) for s in job.get('scenes') or []]
    lists = [SideList(s, clk) for s in job.get('lists') or []]
    badge = [Badge(job['badge'], clk)] if job.get('badge') else []
    busy = lambda a, b: any(o.a < b and a < o.b for o in lists + badge)
    caps = Captions(job, words, clk, busy)
    sfx = []
    for sc in scenes: sfx += sc.sounds()
    for l in lists: sfx += [{'id': SND['click'], 't': ta, 'vol': -25, 'name': 'list item'} for ta, *_ in l.items]
    for b in badge: sfx.append({'id': SND['soft_woosh'], 't': b.a - 0.08, 'vol': -20, 'name': 'badge'})
    THUD = '1ZhkEicFLx0E8gwktevgcAmnygqt2WAe6'   # Click/Cinematic Riser/Cinematic 15: short low impact
    seen = set()
    for gi, g in enumerate(caps.groups):
        bigs = [k for k in g if k in caps.color]
        if bigs and bigs[0] not in seen:
            seen.add(bigs[0]); c = caps.color[bigs[0]]
            if c == 'red':
                sfx.append({'id': THUD, 't': clk.s(bigs[0]), 'vol': -22, 'len': 1.2, 'name': 'red pill thud'})
            else:
                sfx.append({'id': SND['soft_woosh'], 't': clk.s(bigs[0]) - 0.06, 'vol': -24, 'name': 'pill whoosh'})
                sfx.append({'id': SND['tick'], 't': clk.s(bigs[0]), 'vol': -29, 'name': 'pill pop'})
    in_scene = lambda t: any(s_.a - 0.3 <= t < s_.b for s_ in scenes)
    for a, b, m in framing(job, clk):
        if m == 'tight' and a > 0.5 and not in_scene(a):
            sfx.append({'id': '1NXR5AU0_60kqT74uu1RZUyn2n3edXRYn', 't': a - 0.1, 'vol': -27, 'len': 1.4, 'name': 'zoom swell'})
    for l in lists:
        sfx += [{'id': SND['soft_woosh'], 't': ta - 0.05, 'vol': -28, 'name': 'list swoosh'} for ta, *_ in l.items]
    sfx += job.get('sfx_extra') or []
    sfx = [s for s in sfx if 0 <= s['t'] < end - 0.1]
    return clk, scenes, lists, badge, caps, sfx


def render(job, src, outdir, get_sfx=None, get_music=None):
    words = job['words']; end = float(job['end'])
    clk, scenes, lists, badge, caps, sfx_specs = build(job, words, end)
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                                      '-of', 'json', src], capture_output=True, text=True, check=True).stdout)['streams'][0]
    sw, sh_ = int(info['width']), int(info['height'])
    keep = float(job.get('keep', 0.84))
    cw, ch = int(sw * keep) // 2 * 2, int(sh_ * keep) // 2 * 2
    fx, fy = job.get('face', [0.48, 0.32])
    cx = int(max(0, min(sw - cw, sw * fx - cw / 2))) // 2 * 2
    grade = job.get('grade', 'eq=contrast=1.07:brightness=-0.035:saturation=0.88:gamma=0.97,'
                             'colorbalance=rs=0.05:gs=0.0:bs=-0.05:rm=0.03:bm=-0.03:rh=0.03:bh=-0.03,vignette=angle=0.5')
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-t', f'{end:.3f}', '-i', src, '-vf',
                            f'fps={FPS},crop={cw}:{ch}:{cx}:0,{grade},format=rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    sfx = get_sfx(sfx_specs, end) if get_sfx else []
    music = get_music(job['music'], end) if (get_music and job.get('music')) else None
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0',
           '-t', f'{end:.3f}', '-i', src]
    for s in sfx: cmd += ['-i', s['wav']]
    if music: cmd += ['-stream_loop', '-1', '-i', music]
    fc = ['[1:a]aresample=48000,acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80[voice]']
    mix = '[voice]'
    for k, s in enumerate(sfx):
        ms = int(s['t'] * 1000); fc.append(f'[{k + 2}:a]aresample=48000,adelay={ms}|{ms}[x{k}]'); mix += f'[x{k}]'
    if music:
        mi = len(sfx) + 2
        fc.append(f"[{mi}:a]aresample=48000,volume={float(job['music'].get('vol', 0.12))},atrim=0:{end:.3f},afade=t=in:d=1.5[mus]"); mix += '[mus]'
    n_in = len(sfx) + 1 + (1 if music else 0)
    fc.append(f'{mix}amix=inputs={n_in}:normalize=0:duration=first,loudnorm=I=-14:TP=-1.2:LRA=9,aresample=48000,'
              f'afade=t=out:st={end - 0.5:.3f}:d=0.5[af]')
    fc.append(f'[0:v]fade=t=out:st={end - 0.5:.3f}:d=0.5,format=yuv420p[vout]')
    os.makedirs(WORK, exist_ok=True)
    script = os.path.join(WORK, 'andres2_filter.txt'); open(script, 'w').write(';\n'.join(fc))
    final = os.path.join(outdir, 'final.mp4')
    cmd += ['-filter_complex_script', script, '-map', '[vout]', '-map', '[af]', '-t', f'{end:.3f}', '-c:v', 'libx264',
            '-preset', job.get('preset', 'medium'), '-crf', str(job.get('crf', 17)), '-pix_fmt', 'yuv420p', '-r', str(FPS),
            '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', final]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    shots = framing(job, clk)
    zp = float(job.get('punch_z', 1.2))
    scene_starts = [s.a for s in scenes]
    fsz = cw * ch * 3
    nfr = int(round(end * FPS))
    try:
        for fi in range(nfr):
            buf = dec.stdout.read(fsz)
            if len(buf) < fsz:
                buf = last_buf if fi else bytes(fsz)
            last_buf = buf
            t = fi / FPS
            sc = next((s for s in scenes if s.a <= t < s.b), None)
            scf = sc.frame(t) if sc else None
            opaque = scf is not None and (t - sc.a) >= 0.23 and (sc.b - t) >= 0.27
            if opaque:
                enc.stdin.write(scf[0].convert('RGB').tobytes()); continue
            z = zoom_at(t, shots, zp, [s_.b for s_ in scenes])
            # whip into a scene: quick push in the last 0.15 s before it
            blur = 0
            for s0 in scene_starts:
                if s0 - 0.15 <= t < s0 + 0.12:
                    p = min(1.0, (t - (s0 - 0.15)) / 0.27); z *= 1 + 0.12 * p * p; blur = 6 * p
            for s_ in scenes:  # rack focus back to the speaker after a graphic
                if s_.b <= t < s_.b + 0.4: blur = max(blur, 9 * (1 - ease((t - s_.b) / 0.4)))
            base = Image.frombuffer('RGB', (cw, ch), buf)
            bw, bh = cw / z, ch / z
            x0 = (cw - bw) * fx_frame(job); y0 = (ch - bh) * fy_frame(job)
            img = base.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + bw, y0 + bh))
            if blur > 0.5: img = img.filter(ImageFilter.GaussianBlur(blur))
            if scf: img.paste(scf[0], (0, 0), scf[0])
            else:
                for o in lists + badge:
                    r = o.frame(t)
                    if r: img.paste(r[0], (r[1], r[2]), r[0])
                for r in caps.frames(t):
                    img.paste(r[0], (r[1], r[2]), r[0])
            enc.stdin.write(img.tobytes())
    finally:
        enc.stdin.close(); dec.stdout.close()
    dec.wait()
    if enc.wait() != 0: raise RuntimeError('ffmpeg encode failed')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', final, '-vf', 'scale=960:540', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
                    '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', os.path.join(outdir, 'preview.mp4')], check=True)
    return {'final_s': end, 'sfx': len(sfx), 'groups': len(caps.groups), 'shots': shots,
            'final_mb': round(os.path.getsize(final) / 1048576, 1)}


def fx_frame(job): return float(job.get('anchor', [0.5, 0.3])[0])


def fy_frame(job): return float(job.get('anchor', [0.5, 0.3])[1])


def music_cloud(spec, end):
    d = os.path.join(WORK, 'music'); os.makedirs(d, exist_ok=True); p = os.path.join(d, 'music')
    if spec.get('drive'):
        from course import drive_get
        drive_get(spec['drive'], p)
    else:
        import requests
        r = requests.get(spec['url'], timeout=120, headers={'User-Agent': 'Mozilla/5.0'}); r.raise_for_status()
        open(p, 'wb').write(r.content)
    return p
