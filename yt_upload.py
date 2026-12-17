"""Upload a finished video straight from the cloud runner to YouTube.

Uses the channel owner's one-time consent, kept as repo secrets:
YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN. Never print any of them
(run logs are published to the public out branch).
"""
import json
import os

import requests

API = 'https://www.googleapis.com/youtube/v3'


def token():
    for k in ('YT_CLIENT_ID', 'YT_CLIENT_SECRET', 'YT_REFRESH_TOKEN'):
        if not os.environ.get(k):
            raise RuntimeError(f'{k} secret is not set')
    r = requests.post('https://oauth2.googleapis.com/token', timeout=60, data={
        'client_id': os.environ['YT_CLIENT_ID'], 'client_secret': os.environ['YT_CLIENT_SECRET'],
        'refresh_token': os.environ['YT_REFRESH_TOKEN'], 'grant_type': 'refresh_token'})
    if r.status_code != 200:
        raise RuntimeError(f'token refresh failed: {r.status_code} {r.json().get("error")}')
    return r.json()['access_token']


def channel(h):
    r = requests.get(f'{API}/channels', params={'part': 'snippet', 'mine': 'true'}, headers=h, timeout=60)
    items = r.json().get('items') or []
    return {'id': items[0]['id'], 'title': items[0]['snippet']['title']} if items else {'error': r.text[:300]}


def check():
    return channel({'Authorization': 'Bearer ' + token()})


def upload(path, job):
    h = {'Authorization': 'Bearer ' + token()}
    st = {'privacyStatus': job.get('privacy', 'private'), 'selfDeclaredMadeForKids': False}
    if job.get('publish_at'):  # scheduled: must be private until then
        st['privacyStatus'] = 'private'
        st['publishAt'] = job['publish_at']
    body = {'snippet': {'title': job['title'], 'description': job.get('description', ''),
                        'tags': job.get('tags', []), 'categoryId': str(job.get('category', '22'))},
            'status': st}
    size = os.path.getsize(path)
    r = requests.post(f'https://www.googleapis.com/upload/youtube/v3/videos', timeout=60,
                      params={'uploadType': 'resumable', 'part': 'snippet,status'},
                      headers={**h, 'Content-Type': 'application/json; charset=UTF-8',
                               'X-Upload-Content-Type': 'video/*', 'X-Upload-Content-Length': str(size)},
                      data=json.dumps(body))
    if r.status_code != 200:
        raise RuntimeError(f'upload start failed {r.status_code}: {r.text[:500]}')
    with open(path, 'rb') as f:
        r = requests.put(r.headers['Location'], data=f, timeout=3600,
                         headers={'Content-Type': 'video/*', 'Content-Length': str(size)})
    if r.status_code not in (200, 201):
        raise RuntimeError(f'upload failed {r.status_code}: {r.text[:500]}')
    v = r.json()
    out = {'id': v['id'], 'url': 'https://youtu.be/' + v['id'], 'studio': f"https://studio.youtube.com/video/{v['id']}/edit",
           'privacy': v['status'].get('privacyStatus'), 'publish_at': v['status'].get('publishAt'),
           'upload_status': v['status'].get('uploadStatus'), 'channel': channel(h)}
    if job.get('try_privacy'):  # test whether YouTube lets this tool change visibility (unverified tools may be locked private)
        u = requests.put(f'{API}/videos', params={'part': 'status'}, headers={**h, 'Content-Type': 'application/json'}, timeout=60,
                         data=json.dumps({'id': v['id'], 'status': {'privacyStatus': job['try_privacy'], 'selfDeclaredMadeForKids': False}}))
        out['try_privacy'] = {'code': u.status_code, 'now': (u.json().get('status') or {}).get('privacyStatus'), 'err': u.text[:300] if u.status_code != 200 else ''}
    if job.get('delete_after'):  # test uploads only
        d = requests.delete(f'{API}/videos', params={'id': v['id']}, headers=h, timeout=60)
        out['deleted'] = d.status_code
    return out
