# Reel renderer

Short-form reel editing that runs on GitHub's servers, so raw footage never has to be downloaded locally.

- `jobs/<id>.json` with `"step": "transcribe"` → word timings in `out/<id>/words.json` (branch `out`)
- same file with `"step": "render"` plus `words` (with `cut` flags), `hook`, `cap` → `out/<id>/final.mp4`

Source videos are pulled from Google Drive by file id (shared as "anyone with the link").
