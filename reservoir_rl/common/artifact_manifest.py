"""File integrity checks shared by training and offline plotting."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_artifact_manifest(path, *, replotted_trajectory=None):
    """Reject altered, missing or foreign-run artifacts; return the manifest."""
    path = Path(path)
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError('Cannot read artifact manifest: '+str(exc)) from exc
    if not isinstance(manifest, dict) or manifest.get('schema') != 'cascade_artifact_manifest_v1':
        raise ValueError('Unsupported artifact manifest schema')
    run_id = manifest.get('run_id')
    if not isinstance(run_id, str) or len(run_id) != 64:
        raise ValueError('Artifact manifest requires a run_id')
    entries = manifest.get('artifacts')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Artifact manifest requires a nonempty artifacts list')
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Every artifact manifest entry must be an object')
        relative = entry.get('path')
        if not isinstance(relative, str) or not relative or relative in seen:
            raise ValueError('Artifact paths must be distinct nonempty strings')
        seen.add(relative)
        artifact = Path(relative)
        artifact = artifact if artifact.is_absolute() else path.parent/artifact
        if replotted_trajectory is not None and artifact.resolve() == replotted_trajectory:
            continue
        if not artifact.is_file():
            raise ValueError('Artifact is missing: '+str(artifact))
        if entry.get('bytes') != artifact.stat().st_size:
            raise ValueError('Artifact size mismatch: '+str(artifact))
        if entry.get('sha256') != sha256_file(artifact):
            raise ValueError('Artifact hash mismatch: '+str(artifact))
    return manifest
