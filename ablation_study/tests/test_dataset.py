"""Integrity checks on the collected public corpus, not synthetic predictions."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_integrity_and_independence():
    records = json.loads((ROOT / 'manifest.json').read_text())
    assert len(records) == 35
    assert Counter(r['category'] for r in records if r['split'] == 'test') == {
        'speech_only': 8, 'sounds_only': 6, 'speech_and_sounds': 10, 'difficult_cases': 6}
    assert sum(r['split'] == 'tuning' for r in records) == 5
    speakers, sources, hashes = [], [], []
    for r in records:
        p = ROOT / r['file_path']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r['sha256']
        info = sf.info(p)
        assert info.samplerate == 16000 and info.channels == 1
        assert 5 <= info.duration <= 20
        assert abs(info.duration - r['duration']) < 1 / 16000
        hashes.append(r['sha256'])
        for c in r['components']:
            assert 'CC-BY' in c['license']
            assert c['source_url'].startswith('https://')
            if 'speaker' in c: speakers.append(c['speaker'])
            if 'source_recording_id' in c: sources.append(c['source_recording_id'])
    for ids in (speakers, sources, hashes): assert len(ids) == len(set(ids))


def test_annotations_do_not_invent_attributes():
    rows = list(csv.DictReader((ROOT / 'annotations.csv').open(encoding='utf-8')))
    assert len(rows) == 35
    for r in rows:
        for k in ('vocal_expression', 'verified_age_group', 'verified_voice_label', 'semantic_topic', 'textual_tone'):
            assert r[k] == 'unknown'
        assert 'constructed' in r['verification_status']
        assert 'human verification' in r['verification_status']

def test_fsd_development_source_exclusion():
    import io, zipfile
    import pytest
    archive=ROOT/'cache/FSD50K.ground_truth.zip'
    if not archive.exists():pytest.skip('Download source metadata with collect_dataset.py to independently repeat exclusion audit')
    provenance=json.loads((ROOT/'dataset_provenance.json').read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==provenance['fsd_ground_truth_sha256']
    with zipfile.ZipFile(archive) as z:
        filename=next(n for n in z.namelist() if n.endswith('/dev.csv'))
        excluded={r['fname'] for r in csv.DictReader(io.StringIO(z.read(filename).decode()))}
    records=json.loads((ROOT/'manifest.json').read_text())
    selected={c['source_recording_id'] for r in records for c in r['components'] if 'source_recording_id' in c}
    assert selected.isdisjoint(excluded)
    assert len(excluded)==provenance['fsd_dev_ids_excluded']
