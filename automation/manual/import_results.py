"""Import a result bundle made on the server (`labrun.sh collect`, or a one-click kit's export.sh) into the repository.

    python automation/manual/import_results.py <..._results_YYYYmmdd_HHMMSS.tar.gz> [--repo .] [--dry-run]

Layout written, the same as the relay's:
    results/<ID>/files/_relay/...           log tails
    results/<ID>/files/code/outputs/...     the job's small result files (replaced on every import, like the relay)
    results/<ID>/manual_status.json         what labrun.sh saw (state, exit code, GPU, start / finish times)
    results/<ID>/relay_status.json          gets the state the relay would have written (completed / timeout /
                                            failed / running) and a history entry, so that a relay that comes back
                                            later treats these jobs as handled.
Nothing is written when a member name is unsafe or the privacy scan finds a home path, an IPv4 address or a raw
host name; the hits are listed (exit code 3).
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import tarfile

ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
TOP_RE = re.compile(r'^[A-Za-z0-9_-]+_results_\d{8}_\d{6}$')   # labrun.sh collect or a one-click kit's export.sh
RESULT_EXT = {'.json', '.md', '.csv', '.txt', '.png', '.yaml', '.tsv'}
TEXT_EXT = RESULT_EXT - {'.png'}
PRIVACY = [('home path', re.compile(r'/home/[A-Za-z0-9_.-]+')),
           ('IPv4 address', re.compile(r'(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])')),
           ('host name', re.compile(r'host=(?!<HOST>|<HOSTNAME>)[^\s,;]+'))]


def now_iso():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def read_members(path):
    with tarfile.open(str(path), mode='r:gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        out = {}
        for m in members:
            out[m.name] = tar.extractfile(m).read()
    return out


def check_names(files):
    tops = set(n.split('/')[0] for n in files)
    if len(tops) != 1 or not TOP_RE.match(next(iter(tops))):
        raise SystemExit('unexpected bundle layout: top folders %s' % sorted(tops))
    for n in files:
        if n.startswith('/') or '\\' in n or any(p in ('', '.', '..') for p in n.split('/')):
            raise SystemExit('unsafe member name: %r' % n)
    return next(iter(tops))


def text(data):
    return data.decode('utf-8', 'replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle')
    ap.add_argument('--repo', default='.')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    files = read_members(a.bundle)
    top = check_names(files)

    jobs = {}
    for n, data in files.items():
        parts = n.split('/')[1:]
        if len(parts) < 2:
            continue                                   # STATUS.txt at the top
        jid = parts[0]
        if not ID_RE.match(jid):
            raise SystemExit('bad job id in bundle: %r' % jid)
        jobs.setdefault(jid, {'files': {}, 'meta': {}})
        if parts[1] == 'files' and len(parts) > 2:
            rel = '/'.join(parts[2:])
            if os.path.splitext(rel)[1].lower() in RESULT_EXT:
                jobs[jid]['files'][rel] = data
        elif len(parts) == 2:
            jobs[jid]['meta'][parts[1]] = text(data).strip()

    hits = []
    for n, data in files.items():
        if os.path.splitext(n)[1].lower() not in TEXT_EXT:
            continue
        s = text(data)
        for what, rx in PRIVACY:
            for m in rx.finditer(s):
                hits.append('%s: %s %r' % (n, what, m.group(0)[:60]))
    if hits:
        print('PRIVACY SCAN FAILED, nothing written:')
        for h in hits[:40]:
            print('  ' + h)
        raise SystemExit(3)

    status_txt = text(files.get(top + '/STATUS.txt', b''))
    summary = []
    for jid, j in sorted(jobs.items()):
        meta = j['meta']
        state_line = meta.get('STATE.txt', 'unknown').split()
        state = state_line[0] if state_line else 'unknown'
        rc = int(state_line[1]) if state == 'finished' and len(state_line) > 1 and state_line[1].isdigit() else None
        starts = sorted((k for k in meta if k.startswith('STARTED_attempt')), key=lambda k: int(re.sub(r'\D', '', k) or 0))
        attempt = int(re.sub(r'\D', '', starts[-1])) if starts else None
        started = meta.get('STARTED_attempt%d.txt' % attempt) if attempt else None
        finished = meta.get('FINISHED_attempt%d.txt' % attempt) if attempt else None
        manual = dict(source=top, imported_at=now_iso(), state=state, exit_code=rc, gpu=meta.get('GPU.txt') or None,
                      attempt=attempt, started_at=started, finished_at=finished, n_files=len(j['files']),
                      collect_stderr=meta.get('collect_stderr.txt') or None, reused=meta.get('REUSED.txt') or None)
        if state == 'finished':
            relay_state = 'completed' if rc == 0 else ('timeout' if rc == 124 else 'failed')
        elif state == 'running':
            relay_state = 'running'
        else:
            relay_state = None
        summary.append('%-34s %-12s rc=%-4s files=%d -> %s' % (jid, state, rc, len(j['files']), relay_state or 'unchanged'))
        if a.dry_run:
            continue
        dest = repo / 'results' / jid
        if j['files']:
            if (dest / 'files').is_dir():
                shutil.rmtree(str(dest / 'files'))
            for rel, data in sorted(j['files'].items()):
                p = dest / 'files' / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'manual_status.json').write_text(json.dumps(manual, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if relay_state:
            sp = dest / 'relay_status.json'
            st = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {'job_id': jid, 'attempts': 0, 'history': []}
            note = '人工中转（labrun.sh，%s）' % top
            if relay_state == 'failed':
                note += '：退出码 %s' % rc
            elif relay_state == 'timeout':
                note += '：超过 max_hours 被终止'
            elif relay_state == 'running':
                note += '：运行中，GPU=%s' % (meta.get('GPU.txt') or '?')
            st['state'] = relay_state
            st['note'] = note
            st['gpus'] = meta.get('GPU.txt') or st.get('gpus')
            if attempt:
                st['attempts'] = max(int(st.get('attempts') or 0), attempt)
            if started:
                st['started_at'] = started
            if relay_state != 'running':
                st['exit_code'] = rc
                st['finished_at'] = finished or now_iso()
            st.setdefault('history', []).append({'time': now_iso(), 'state': relay_state, 'note': note})
            st['updated_at'] = now_iso()
            sp.write_text(json.dumps(st, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('bundle %s: %d jobs%s' % (top, len(jobs), ' (dry run)' if a.dry_run else ''))
    for s in summary:
        print('  ' + s)
    if status_txt:
        print('\n' + status_txt)


if __name__ == '__main__':
    main()
