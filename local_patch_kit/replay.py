#!/usr/bin/env python
"""Replay the registered local patch set, rehearsing everything before touching the target."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import time


def git(root, *args, data=None):
    return subprocess.run(['git', '-c', 'core.autocrlf=false', '-C', str(root), *args], input=data, capture_output=True, check=False)


def safe_path(value):
    p = PurePosixPath(value)
    if (not value or '\\' in value or ':' in value or p.is_absolute()
            or any(x in ('..', '.git') for x in p.parts)):
        raise ValueError('unsafe path: ' + value)
    return p.as_posix()


def read_regular(root, name):
    p = root / name
    for parent in (p, *p.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError('symlink path: ' + name)
    return p.read_bytes() if p.exists() else None


def load_manifest(manifest):
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    if spec.get('version') != 1:
        raise ValueError('unsupported manifest version')
    entries, seen, owned = [], set(), set()
    for entry in spec['entries']:
        name = entry['id']
        if name in seen or not set(entry.get('depends_on', [])).issubset(seen):
            raise ValueError('duplicate id or unmet dependency: ' + name)
        seen.add(name)
        paths = [safe_path(p) for p in entry['paths']]
        if len(paths) != len(set(paths)) or owned.intersection(paths):
            raise ValueError('overlapping patch paths: ' + name + '; consolidate their final state first')
        owned.update(paths)
        patch_path = manifest.parent / safe_path(entry['patch'])
        data = patch_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('patch hash mismatch: ' + name)
        chunks = re.split(rb'(?=^diff --git )', data, flags=re.MULTILINE)
        chunks = [x for x in chunks if x.strip()]
        found = []
        for chunk in chunks:
            result = subprocess.run(['git', 'apply', '--numstat', '-z', '-'], input=chunk, capture_output=True, check=False)
            records = result.stdout.split(b'\0')
            if result.returncode or len(records) != 2:
                raise ValueError('invalid single-file patch: ' + name)
            path = safe_path(records[0].split(b'\t', 2)[2].decode('utf-8'))
            # No mode changes, binary payloads, renames or deletions: those require explicit support.
            if (not chunk.startswith(b'diff --git a/' + path.encode() + b' b/' + path.encode() + b'\n')
                    or re.search(rb'^(?:GIT binary patch|deleted file mode [0-7]+|new mode [0-7]+|old mode [0-7]+|new file mode 120000)$',
                                 chunk, flags=re.MULTILINE)):
                raise ValueError('unsupported patch path/mode: ' + name)
            found.append((path, chunk))
        if sorted(p for p, _ in found) != sorted(paths):
            raise ValueError('patch paths differ from manifest: ' + name)
        entries.append((entry, found))
    return entries


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.replay-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def replay(root, manifest, *, apply=False, workspace=None):
    root, manifest = Path(root).resolve(), Path(manifest).resolve()
    if git(root, 'rev-parse', '--show-toplevel').returncode:
        raise ValueError('target is not a git checkout')
    workspace = Path(workspace or manifest.parent / 'scratch').resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    lock_path = workspace / ('apply-' + hashlib.sha256(str(root).encode()).hexdigest()[:16] + '.lock')
    lock = None
    try:
        if apply:
            try:
                lock = lock_path.open('x')
                lock.write(str(os.getpid()))
                lock.flush()
            except FileExistsError as exc:
                raise RuntimeError('another replay holds ' + str(lock_path)) from exc
        entries = load_manifest(manifest)
        paths = sorted(p for _, chunks in entries for p, _ in chunks)
        original = {p: read_regular(root, p) for p in paths}
        items = []
        with tempfile.TemporaryDirectory(prefix='rehearsal-', dir=workspace) as tmp:
            stage = Path(tmp)
            initialized = git(stage, 'init', '-q')
            if initialized.returncode:
                raise RuntimeError(initialized.stderr.decode(errors='replace'))
            for p, data in original.items():
                if data is not None:
                    q = stage / p
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(data.replace(b'\r\n', b'\n'))
            for entry, chunks in entries:
                states = []
                for p, chunk in chunks:
                    if git(stage, 'apply', '--reverse', '--check', '-', data=chunk).returncode == 0:
                        states.append('present')
                        continue
                    check = git(stage, 'apply', '--check', '-', data=chunk)
                    if check.returncode:
                        raise RuntimeError('conflict: ' + entry['id'] + ' / ' + p + '\n' + check.stderr.decode(errors='replace'))
                    result = git(stage, 'apply', '-', data=chunk)
                    if result.returncode:
                        raise RuntimeError('apply failed: ' + result.stderr.decode(errors='replace'))
                    if git(stage, 'apply', '--reverse', '--check', '-', data=chunk).returncode:
                        raise RuntimeError('post-apply verification failed: ' + p)
                    states.append('restored')
                items.append(dict(id=entry['id'], state='present' if all(s == 'present' for s in states) else 'restored', files=len(chunks)))
            final = {p: read_regular(stage, p) for p in paths}
            # Keep each existing file's CRLF convention; global Git settings must not rewrite it.
            for p, data in final.items():
                old = original[p]
                if old and old.count(b'\n') == old.count(b'\r\n') and b'\r\n' in old:
                    final[p] = data.replace(b'\n', b'\r\n')
            for p, data in final.items():
                if data is not None and p.endswith('.py'):
                    ast.parse(data, filename=p)
            changed = [p for p in paths if final[p] != original[p]]
            # Any edit made by another session invalidates the entire rehearsal.
            if any(read_regular(root, p) != original[p] for p in paths):
                raise RuntimeError('target changed concurrently; rehearsal discarded')
            backup = None
            if apply and changed:
                backup = manifest.parent / 'backups' / (time.strftime('%Y%m%d-%H%M%S') + '-' + str(time.time_ns()))
                backup.mkdir(parents=True)
                for p in changed:
                    if original[p] is not None:
                        q = backup / p
                        q.parent.mkdir(parents=True, exist_ok=True)
                        q.write_bytes(original[p])
                (backup / 'recovery.json').write_text(json.dumps(dict(root=str(root), missing=[p for p in changed if original[p] is None], changed=changed), indent=2), encoding='utf-8')
                written = []
                try:
                    for p in changed:
                        if read_regular(root, p) != original[p]:
                            raise RuntimeError('target changed concurrently: ' + p)
                        atomic_write(root / p, final[p])
                        written.append(p)
                    if any(read_regular(root, p) != final[p] for p in paths):
                        raise RuntimeError('read-back mismatch after installation')
                except BaseException:
                    for p in reversed(written):
                        # Never overwrite a concurrent editor's newer data during rollback.
                        if read_regular(root, p) != final[p]:
                            continue
                        if original[p] is None:
                            (root / p).unlink()
                        else:
                            atomic_write(root / p, original[p])
                    raise
        return dict(status='applied' if apply else 'ready', root=str(root), topics=len(items), files=len(paths), changed=changed, items=items, backup=str(backup) if backup else None, validation='git apply/reverse + Python AST; not a functional regression suite', restart_required=bool(apply and changed))
    finally:
        if lock is not None:
            lock.close()
            lock_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest')
    source.add_argument('--patch', help='legacy explicit patch; gets the same rehearsal and safety checks')
    parser.add_argument('--check', action='store_true', help='rehearse without changing target')
    parser.add_argument('--workspace')
    parser.add_argument('--report')
    args = parser.parse_args()
    try:
        manifest = args.manifest
        if args.patch:
            data = Path(args.patch).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            kit = Path(__file__).resolve().parent.parent / 'patches/replay-kit/legacy' / digest
            kit.mkdir(parents=True, exist_ok=True)
            stats = subprocess.run(['git', 'apply', '--numstat', '-z', '-'], input=data, capture_output=True, check=True)
            paths = [r.split(b'\t', 2)[2].decode('utf-8') for r in stats.stdout.split(b'\0') if r]
            atomic_write(kit / 'explicit.patch', data)
            manifest = kit / 'manifest.json'
            atomic_write(manifest, json.dumps(dict(version=1, entries=[dict(id='explicit', patch='explicit.patch', sha256=digest, paths=paths)])).encode('utf-8'))
        result = replay(args.root, manifest, apply=not args.check, workspace=args.workspace)
        code = 0
    except Exception as exc:
        result, code = dict(status='failed', error=str(exc)), 1
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        atomic_write(Path(args.report), (text + '\n').encode('utf-8'))
    print(text)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
