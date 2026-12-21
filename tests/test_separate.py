from pathlib import Path
import karaoke.separate as separate
from karaoke.config import Config


def _demucs_cfg():
    cfg = Config()
    cfg.models.separation = "demucs"
    return cfg


def test_default_separation_is_roformer_and_places_stems(tmp_path, monkeypatch):
    song = tmp_path / "song.flac"; song.write_bytes(b"x")
    instrumental, vocals = tmp_path / "instrumental.flac", tmp_path / "vocals.flac"
    seen = {}

    def fake_roformer(song_path, out_dir, model, model_dir):
        seen["model"] = model
        out_dir.mkdir(parents=True)
        (out_dir / "vocals.flac").write_bytes(b"v"); (out_dir / "no_vocals.flac").write_bytes(b"n")
        return out_dir / "vocals.flac", out_dir / "no_vocals.flac"

    def no_demucs(*a, **k):
        raise AssertionError("demucs must not run in roformer mode")
    monkeypatch.setattr(separate, "_run_roformer", fake_roformer)
    monkeypatch.setattr(separate, "_run_demucs", no_demucs)

    separate.separate(song, instrumental, vocals, Config())
    assert seen["model"] == "melband_roformer_inst_v2.ckpt"
    assert vocals.read_bytes() == b"v"
    assert instrumental.read_bytes() == b"n"


def test_separate_runs_demucs_and_places_stems(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"; song.write_bytes(b"x")
    instrumental = tmp_path / "instrumental.wav"
    vocals = tmp_path / "vocals.flac"

    def fake_run_demucs(song_path, out_dir, model, device):
        stem_dir = Path(out_dir) / model / song_path.stem
        stem_dir.mkdir(parents=True)
        (stem_dir / "vocals.flac").write_bytes(b"v")
        (stem_dir / "no_vocals.flac").write_bytes(b"n")
        return stem_dir
    monkeypatch.setattr(separate, "_run_demucs", fake_run_demucs)

    separate.separate(song, instrumental, vocals, _demucs_cfg())
    assert vocals.read_bytes() == b"v"
    assert instrumental.read_bytes() == b"n"


def test_separate_uses_supplied_instrumental(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"; song.write_bytes(b"x")
    supplied = tmp_path / "mine.wav"; supplied.write_bytes(b"SUP")
    instrumental = tmp_path / "instrumental.wav"
    vocals = tmp_path / "vocals.flac"

    def fake_run_demucs(song_path, out_dir, model, device):
        d = Path(out_dir) / model / song_path.stem; d.mkdir(parents=True)
        (d / "vocals.flac").write_bytes(b"v"); (d / "no_vocals.flac").write_bytes(b"n")
        return d
    monkeypatch.setattr(separate, "_run_demucs", fake_run_demucs)
    monkeypatch.setattr(separate, "_resolve_instrumental_source",
                        lambda src, workdir: supplied)

    separate.separate(song, instrumental, vocals, _demucs_cfg(),
                      supplied_instrumental=str(supplied))
    assert vocals.read_bytes() == b"v"
    assert instrumental.read_bytes() == b"SUP"


def _lead_backing_cfg():
    cfg = Config()
    cfg.models.separation = "lead_backing"
    return cfg


def _fake_stems(sr=100, n=200):
    """Fake _run_demucs / _run_karaoke writing constant-valued PCM_16 stems:
    no_vocals 0.25, vocals 0.5 -> lead 0.25 + backing 0.25."""
    import numpy as np
    import soundfile as sf

    def w(path, v):
        sf.write(str(path), np.full((n, 2), v), sr, subtype="PCM_16")

    def fake_demucs(song_path, out_dir, model, device):
        d = Path(out_dir) / "demucs"; d.mkdir(parents=True)
        w(d / "no_vocals.flac", 0.25); w(d / "vocals.flac", 0.5)
        return d

    def fake_karaoke(vocals_path, out_dir, model, model_dir):
        out_dir.mkdir(parents=True)
        w(out_dir / "lead.flac", 0.25); w(out_dir / "backing.flac", 0.25)
        return out_dir / "lead.flac", out_dir / "backing.flac"
    return fake_demucs, fake_karaoke


def test_lead_backing_keeps_backing_in_instrumental(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    fake_demucs, fake_karaoke = _fake_stems()
    monkeypatch.setattr(separate, "_run_demucs", fake_demucs)
    monkeypatch.setattr(separate, "_run_karaoke", fake_karaoke)
    song = tmp_path / "song.flac"; song.write_bytes(b"x")
    instrumental, vocals = tmp_path / "instrumental.flac", tmp_path / "vocals.flac"

    separate.separate(song, instrumental, vocals, _lead_backing_cfg())

    def val(p):
        return float(np.mean(sf.read(str(p))[0]))
    assert val(instrumental) == 0.5          # no_vocals + backing
    assert val(vocals) == 0.25               # lead only, for alignment
    assert val(tmp_path / "backing.flac") == 0.25
    assert val(tmp_path / "vocals.all.flac") == 0.5


def test_lead_backing_with_supplied_instrumental_still_splits_lead(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    fake_demucs, fake_karaoke = _fake_stems()
    monkeypatch.setattr(separate, "_run_demucs", fake_demucs)
    monkeypatch.setattr(separate, "_run_karaoke", fake_karaoke)
    supplied = tmp_path / "mine.wav"; supplied.write_bytes(b"SUP")
    monkeypatch.setattr(separate, "_resolve_instrumental_source", lambda src, workdir: supplied)
    song = tmp_path / "song.flac"; song.write_bytes(b"x")
    instrumental, vocals = tmp_path / "instrumental.flac", tmp_path / "vocals.flac"

    separate.separate(song, instrumental, vocals, _lead_backing_cfg(),
                      supplied_instrumental=str(supplied))
    assert instrumental.read_bytes() == b"SUP"
    assert float(np.mean(sf.read(str(vocals))[0])) == 0.25


def test_unknown_separation_mode_rejected(tmp_path):
    import pytest
    cfg = Config(); cfg.models.separation = "magic"
    with pytest.raises(ValueError, match="separation"):
        separate.separate(tmp_path / "song.flac", tmp_path / "i.flac",
                          tmp_path / "v.flac", cfg)
