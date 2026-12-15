"""Sound effects, b-roll and punch-in zooms for render.py.

Timing for every entry (pick one):
  "w": word index (its start)  | "s": source seconds | "t": output seconds
  end (b-roll only): "we": word index (its end) | "e": source seconds | "te": output seconds | "dur": seconds
  "off": shift in seconds (e.g. -0.15 so a whoosh lands just before the cut)

job["sfx"]   = [{"id": drive_id, "w": 12, "off": -0.1, "vol": -14, "len": 1.5, "name": "whoosh"}]
               vol = target peak in dBFS (voice usually peaks around -3..-6)
job["broll"] = [{"drive": id, "w": 20, "we": 27, "from": 2.0, "push": 1.06, "name": "gym"}]
               video or image (HEIC ok); full screen, muted; push = slow zoom-in factor
job["punch"] = {"z": 1.15, "cy": 0.35}  alternate normal / punched-in framing on every cut
job["zooms"] = [{"s": 10, "e": 14, "z": 1.2}]  explicit punch-ins (source seconds); "push": end zoom for a slow push
"""
import os, subprocess, json
import numpy as np

W, H, FPS = 1080, 1920, 30
WORK = os.environ.get('WORK', '/tmp/reel')


def _get(fid):
    d = os.path.join(WORK, 'fx'); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, fid)
    if not os.path.exists(p) or os.path.getsize(p) < 100:
        try:
            from course import drive_get
            drive_get(fid, p)
        except Exception as e:
            print('token download failed, trying gdown:', e)
            import gdown
            gdown.download(id=fid, output=p, quiet=True)
    return p


def _at(spec, words, src_to_out, segs, k_w='w', k_s='s', k_t='t', use_end=False):
    if spec.get(k_t) is not None:
        return float(spec[k_t])
    if spec.get(k_w) is not None:
        w = words[int(spec[k_w])]
        return src_to_out(float(w['e'] if use_end else w['s']), segs)
    if spec.get(k_s) is not None:
        return src_to_out(float(spec[k_s]), segs)
    return None


def prep_sfx(job, words, segs, src_to_out, out_dur):
    out = []
    os.makedirs(os.path.join(WORK, 'fx'), exist_ok=True)
    for k, sp in enumerate(job.get('sfx') or []):
        t = _at(sp, words, src_to_out, segs)
        if t is None:
            continue
        t = max(0.0, t + float(sp.get('off', 0)))
        if t >= out_dur - 0.05:
            continue
        src = sp['path'] if sp.get('path') else _get(sp['id'])
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True, check=True)
        a = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2).copy()
        # skip leading silence so the sound hits exactly at t
        lvl = np.abs(a).max(axis=1)
        pk = lvl.max() if len(lvl) else 0
        if pk <= 0:
            continue
        st = int(np.argmax(lvl > pk * 0.05)) if sp.get('trim_lead', True) else 0
        a = a[max(0, st - 48):]
        if sp.get('len'):
            n = int(float(sp['len']) * 48000); a = a[:n]
            f = min(len(a), 4800); a[-f:] *= np.linspace(1, 0, f)[:, None]
        a *= (10 ** (float(sp.get('vol', -12)) / 20)) / pk
        wav = os.path.join(WORK, 'fx', f'sfx{k}.wav')
        import wave
        with wave.open(wav, 'wb') as wf:
            wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(48000)
            wf.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
        out.append({'wav': wav, 't': round(t, 3), 'name': sp.get('name', sp.get('id', 'sfx'))})
    return out


def _is_image(path):
    try:
        from PIL import Image
        try:
            import pillow_heif; pillow_heif.register_heif_opener()
        except Exception:
            pass
        Image.open(path).verify()
        return True
    except Exception:
        return False


def prep_broll(job, words, segs, src_to_out, out_dur):
    out = []
    for k, sp in enumerate(job.get('broll') or []):
        a = _at(sp, words, src_to_out, segs)
        if a is None:
            continue
        a = max(0.0, a + float(sp.get('off', 0)))
        b = _at(sp, words, src_to_out, segs, 'we', 'e', 'te', use_end=True)
        if b is None:
            b = a + float(sp.get('dur', 2.0))
        b = min(out_dur, b + float(sp.get('off_end', 0)))
        if b - a < 0.2:
            continue
        d = b - a
        src = _get(sp['drive'])
        push = float(sp.get('push', 1.0))
        n = max(1, int(d * FPS))
        if _is_image(src):
            from PIL import Image, ImageOps
            jpg = os.path.join(WORK, 'fx', f"broll{k}.jpg")
            im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
            # cover-crop to 9:16 at 2x so the slow zoom stays smooth
            tw, th = W * 2, H * 2
            sc = max(tw / im.width, th / im.height)
            im = im.resize((int(im.width * sc + 1), int(im.height * sc + 1)), Image.LANCZOS)
            if sp.get('fit') == 'blur' or (sp.get('fit') is None and (im.width / im.height) < (W / H) * 0.75):
                # very different shape (e.g. portrait photo in a landscape video): whole photo over a blurred copy
                from PIL import ImageFilter, ImageEnhance
                bg = im.crop(((im.width - tw) // 2, (im.height - th) // 2, (im.width - tw) // 2 + tw, (im.height - th) // 2 + th))
                bg = ImageEnhance.Brightness(bg.filter(ImageFilter.GaussianBlur(40))).enhance(0.55)
                fs = min(tw / im.width, th / im.height) * 0.94
                fg = im.resize((int(im.width * fs), int(im.height * fs)), Image.LANCZOS)
                bg.paste(fg, ((tw - fg.width) // 2, (th - fg.height) // 2))
                bg.save(jpg, quality=92)
            else:
                l, t = (im.width - tw) // 2, int((im.height - th) * float(sp.get('cy', 0.5)))
                im.crop((l, t, l + tw, t + th)).save(jpg, quality=92)
            inp = ['-loop', '1', '-framerate', str(FPS), '-t', f'{d + 0.1:.3f}', '-i', jpg]
            z = f"1+{push - 1:.4f}*on/{n}" if push != 1 else '1'
            chain = (f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
                     f"format=yuv420p,setsar=1,setpts=PTS-STARTPTS+{a:.3f}/TB")
        else:
            inp = ['-ss', f"{float(sp.get('from', 0)):.3f}", '-t', f'{d + 0.1:.3f}', '-i', src]
            chain = f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            if push != 1:
                z = f"1+{push - 1:.4f}*in/{n}"
                chain += f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
            if sp.get('cy') is not None:  # cover-crop window position (0 top .. 1 bottom)
                chain = chain.replace(f"crop={W}:{H},", f"crop={W}:{H}:(iw-{W})/2:(ih-{H})*{float(sp['cy'])},")
            chain += ("hue=s=0," if sp.get('bw') else '') + f"format=yuv420p,setsar=1,setpts=PTS-STARTPTS+{a:.3f}/TB"
        out.append({'input': inp, 'chain': chain, 'a': round(a, 3), 'b': round(b, 3), 'name': sp.get('name', sp['drive'])})
    return out


def seg_zooms(job, segs):
    zs = [{'z': 1.0, 'cy': 0.4} for _ in segs]
    p = job.get('punch')
    if p:
        on = False
        for i in range(len(segs)):
            if i in set(p.get('skip', [])):
                continue
            if i > 0:
                on = not on
            if on:
                zs[i] = {'z': float(p.get('z', 1.15)), 'cy': float(p.get('cy', 0.35))}
    for zz in job.get('zooms') or []:
        for i, (s, e) in enumerate(segs):
            if float(zz['s']) <= s + 0.05 and s < float(zz['e']):
                zs[i] = {'z': float(zz.get('z', 1.15)), 'cy': float(zz.get('cy', 0.35))}
                if zz.get('push'):
                    zs[i]['push'] = float(zz['push'])
                if zz.get('bw'):
                    zs[i]['bw'] = True
    return zs


def zoom_filter(z, d, w=W, h=H):
    """Filter text (ending in ',') applied to a W x H segment."""
    bw = 'hue=s=0,' if z.get('bw') else ''
    return bw + _zoom(z, d, w, h)


def _zoom(z, d, w, h):
    zz, cy = z.get('z', 1.0), z.get('cy', 0.4)
    if z.get('push'):
        n = max(1, int(d * FPS))
        e = f"{zz}+{z['push'] - zz:.4f}*in/{n}"
        return f"zoompan=z='{e}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*{cy}':d=1:s={w}x{h}:fps={FPS},"
    if abs(zz - 1) < 1e-3:
        return ''
    sw, shh = int(w * zz / 2) * 2, int(h * zz / 2) * 2
    return f"scale={sw}:{shh},crop={w}:{h}:{(sw - w) // 2}:{int((shh - h) * cy)},"
