"""Have Gemini watch a video WITH its audio and return an edit log (zooms, transitions, text, sounds).

job (step "watch"): drive_id, prompt (optional extra), crop "w:h:x:y" (optional, e.g. the video band of a phone screen recording)
writes watch.json (model answer) + watch.txt
"""
import json, os, subprocess, time

PROMPT = """You are a senior YouTube video editor. Watch this edit carefully WITH the audio, second by second, and write down
exactly how it was edited so another editor can replicate it 1:1. Times are seconds from the start of this file.
{extra}
Return JSON:
{{
 "summary": {{
   "framing": "how the talking-head shots are framed (wide vs punched-in), typical zoom factors, how often framing changes and on what (cuts, sentences, emphasis)",
   "zoom_style": "punch cut vs smooth zoom; for smooth zooms: speed, easing, typical start/end scale, anchor point",
   "transitions": "every kind of transition used and how it looks (blur, whip, flash, dip, slide)",
   "grade": "colour grade and look",
   "captions": "font family guess, weight, case, size as % of frame height, position, how words appear, max words on screen, highlight colours and box shapes, padding, gaps between words/boxes, shadow",
   "graphics": "every kind of overlay / full-screen graphic, its layout, background, fonts, colours, how elements animate in and out, spacing",
   "music": "genre, mood, tempo, how loud relative to the voice, does it change (drops, swells)",
   "sfx": "which kinds of sound effects are used, on which visual events, how loud relative to the voice",
   "pace": "average shot length, how silences are cut"
 }},
 "events": [
   {{"t": 12.4, "end": 13.1, "kind": "zoom|punch|cut|transition|caption_highlight|overlay|fullscreen_graphic|broll|sfx|music",
     "what": "precise description",
     "scale_from": 1.0, "scale_to": 1.2, "anchor": "face|center|...", "easing": "linear|ease-out|...",
     "sound": "if a sound plays here: what it sounds like (soft whoosh, keyboard typing, mouse click, pop, riser, sub boom, camera shutter, ding, swoosh, paper, glitch...), its length and loudness vs voice"}}
 ]
}}
List EVERY zoom/punch, EVERY transition, EVERY graphic and EVERY sound effect you hear, in time order. Be exact with times."""


def watch(job, src, outdir, status):
    import requests
    key = os.environ['GEMINI_API_KEY']
    vid = src
    if job.get('crop') or job.get('ss') is not None:
        vid = os.path.join(os.path.dirname(src), 'watch_in.mp4')
        tr = (['-ss', str(job['ss'])] if job.get('ss') is not None else []) + (['-t', str(job['t'])] if job.get('t') else [])
        subprocess.run(['ffmpeg', '-y', '-v', 'error', *tr, '-i', src, '-vf', f"crop={job.get('crop', 'iw:ih:0:0')}", '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-c:a', 'aac', '-b:a', '160k', vid], check=True)
    size = os.path.getsize(vid)
    r = requests.post('https://generativelanguage.googleapis.com/upload/v1beta/files', params={'key': key},
                      headers={'X-Goog-Upload-Protocol': 'resumable', 'X-Goog-Upload-Command': 'start',
                               'X-Goog-Upload-Header-Content-Length': str(size), 'X-Goog-Upload-Header-Content-Type': 'video/mp4'},
                      json={'file': {'display_name': os.path.basename(vid)}}, timeout=120)
    r.raise_for_status()
    up = r.headers['X-Goog-Upload-URL']
    with open(vid, 'rb') as f:
        r = requests.post(up, headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize'}, data=f, timeout=900)
    r.raise_for_status()
    fobj = r.json()['file']
    for _ in range(120):
        st = requests.get(f"https://generativelanguage.googleapis.com/v1beta/{fobj['name']}", params={'key': key}, timeout=60).json()
        if st.get('state') == 'ACTIVE': break
        if st.get('state') == 'FAILED': raise RuntimeError('gemini file processing failed')
        time.sleep(5)
    prompt = PROMPT.format(extra=job.get('prompt', ''))
    lst = requests.get('https://generativelanguage.googleapis.com/v1beta/models', params={'key': key, 'pageSize': 200}, timeout=60).json()
    names = [m['name'].split('/')[-1] for m in lst.get('models', []) if 'generateContent' in m.get('supportedGenerationMethods', [])]
    status['available'] = [n for n in names if n.startswith('gemini')][:40]
    import re as _re
    ver = lambda n: tuple(float(x) for x in _re.findall(r'gemini-(\d+(?:\.\d+)?)', n)[:1]) or (0,)
    pros = sorted([n for n in names if n.startswith('gemini') and '-pro' in n and 'tts' not in n and 'image' not in n], key=ver, reverse=True)
    flashes = sorted([n for n in names if n.startswith('gemini') and '-flash' in n and 'lite' not in n and 'tts' not in n and 'image' not in n], key=ver, reverse=True)
    models = job.get('models') or (pros[:3] + flashes[:1])
    status['models_tried'] = []
    for model in models:
        status['models_tried'].append(model)
        try:
            r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent', params={'key': key}, timeout=900,
                              json={'contents': [{'parts': [{'file_data': {'mime_type': 'video/mp4', 'file_uri': fobj['uri']}, 'video_metadata': {'fps': job.get('fps', 4)}}, {'text': prompt}]}],
                                    'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.2, 'maxOutputTokens': 60000}})
            if r.status_code in (429, 503):
                status.setdefault('errors', []).append(f'{model}: {r.status_code}'); time.sleep(30); continue
            r.raise_for_status()
            txt = r.json()['candidates'][0]['content']['parts'][0]['text']
            open(os.path.join(outdir, 'watch.txt'), 'w').write(txt)
            try:
                d = json.loads(txt); json.dump(d, open(os.path.join(outdir, 'watch.json'), 'w'), indent=1)
                status['events'] = len(d.get('events', []))
            except Exception as e:
                status['parse_error'] = str(e)[:200]
            status['model'] = model
            return
        except Exception as e:
            status.setdefault('errors', []).append(f'{model}: {e}'.replace(key, '***')[:300]); time.sleep(10)
    raise RuntimeError('no model answered')
