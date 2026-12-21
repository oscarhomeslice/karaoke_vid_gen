from __future__ import annotations
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional
from karaoke.config import Config


def _mmss(t: float) -> str:
    """Seconds -> M:SS.s for the no_extract readout (e.g. 150.0 -> '2:30.0')."""
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _run_demucs(song_path: Path, out_dir: Path, model: str, device: str) -> Path:
    """Run demucs two-stems (FLAC output); return the directory containing the
    stem FLACs."""
    subprocess.run(
        [sys.executable, "-m", "demucs", "--two-stems", "vocals", "--flac",
         "-n", model, "-d", device, "-o", str(out_dir), str(song_path)],
        check=True,
    )
    return out_dir / model / song_path.stem


SEPARATIONS = ("roformer", "demucs", "lead_backing")


def _model_dir(config: Config) -> Path:
    d = config.models.separator_model_dir
    return Path(d).expanduser() if d else Path.home() / ".cache" / "audio-separator-models"


def _audio_separator(src: Path, out_dir: Path, model: str, model_dir: Path,
                     vocals_name: str, instrumental_name: str, mode: str):
    """Run an audio-separator model on src; return (vocals, instrumental) FLAC
    paths named vocals_name / instrumental_name in out_dir."""
    if importlib.util.find_spec("audio_separator") is None:
        raise RuntimeError(
            f"models.separation = \"{mode}\" needs audio-separator: "
            "pip install -e \".[lead]\"  (or set separation = \"demucs\")")
    out_dir.mkdir(parents=True, exist_ok=True)
    cli = Path(sys.executable).with_name("audio-separator")
    subprocess.run(
        [str(cli) if cli.exists() else "audio-separator", str(src),
         "-m", model, "--output_format", "FLAC",
         "--output_dir", str(out_dir), "--model_file_dir", str(model_dir),
         # normalization only ever scales DOWN to this peak; 1.0 keeps the
         # stems at their true level (so they mix back in correctly).
         "--normalization", "1.0",
         "--custom_output_names",
         json.dumps({"Vocals": vocals_name, "Instrumental": instrumental_name})],
        check=True,
    )
    vocals, instrumental = out_dir / f"{vocals_name}.flac", out_dir / f"{instrumental_name}.flac"
    for f in (vocals, instrumental):
        if not f.exists():
            raise RuntimeError(f"{model} produced no {f.name} in {out_dir}")
    return vocals, instrumental


def _run_karaoke(vocals_path: Path, out_dir: Path, model: str, model_dir: Path):
    """Split a vocal stem into (lead, backing) with an audio-separator karaoke
    model; return the two FLAC paths. The model's "Vocals" stem is the lead and
    its "Instrumental" stem is everything else in the input, i.e. the backing
    vocals when the input is already a vocal stem."""
    return _audio_separator(vocals_path, out_dir, model, model_dir,
                            "lead", "backing", "lead_backing")


def _run_roformer(song_path: Path, out_dir: Path, model: str, model_dir: Path):
    """Vocals vs. instrumental with an audio-separator (RoFormer) model; return
    (vocals, no_vocals). It masks the vocals out of the mix instead of rebuilding
    the band from drum/bass/other stems as Demucs does, so solo instruments
    (an acoustic guitar intro) come through without Demucs's warble."""
    return _audio_separator(song_path, out_dir, model, model_dir,
                            "vocals", "no_vocals", "roformer")


def _mix(a: Path, b: Path, out: Path) -> None:
    """Write a + b (sample-wise, clipped) to out as PCM_16 FLAC."""
    import numpy as np
    import soundfile as sf
    x, sr_a = sf.read(str(a))
    y, sr_b = sf.read(str(b))
    if sr_a != sr_b:
        raise RuntimeError(f"cannot mix {a.name} ({sr_a} Hz) with {b.name} ({sr_b} Hz)")
    if x.ndim == 1 and y.ndim == 2:  # mono + stereo: widen the mono one
        x = np.repeat(x[:, None], y.shape[1], axis=1)
    elif y.ndim == 1 and x.ndim == 2:
        y = np.repeat(y[:, None], x.shape[1], axis=1)
    m = min(len(x), len(y))
    sf.write(str(out), np.clip(x[:m] + y[:m], -1.0, 1.0), sr_a, subtype="PCM_16")


def _resolve_instrumental_source(src: str, workdir: Path) -> Path:
    """A supplied instrumental may be a local file or a URL (downloaded)."""
    from karaoke.acquire import is_url, _download_audio
    if is_url(src):
        return _download_audio(src, workdir / "_supplied")
    return Path(src)


def separate(song: Path, instrumental_out: Path, vocals_out: Path,
             config: Config, supplied_instrumental: Optional[str] = None,
             no_extract_file: Optional[Path] = None) -> None:
    """Stage 2: produce instrumental.flac and vocals.flac.

    models.separation = "roformer" (default) uses one audio-separator model
    (models.separator_model) for both stems; "demucs" uses Demucs two-stems.
    With models.separation = "lead_backing", vocals.flac is the lead vocal only
    (what alignment and onset snapping read), backing.flac and vocals.all.flac
    are written next to it, and the instrumental keeps the backing vocals."""
    song = Path(song)
    mode = config.models.separation
    if mode not in SEPARATIONS:
        raise ValueError(f"[models] separation must be one of {SEPARATIONS}, got {mode!r}")
    with tempfile.TemporaryDirectory() as tmp:
        if mode == "roformer":
            print(f"[separate] {config.models.separator_model}")
            vocals_src, no_vocals = _run_roformer(song, Path(tmp) / "roformer",
                                                  config.models.separator_model,
                                                  _model_dir(config))
            shutil.copyfile(vocals_src, vocals_out)
        else:
            stem_dir = _run_demucs(song, Path(tmp),
                                   config.models.demucs_model, config.models.device)
            no_vocals = stem_dir / "no_vocals.flac"
        if mode == "lead_backing":
            print("[separate] splitting the vocal stem into lead + backing "
                  f"({config.models.karaoke_model})")
            lead, backing = _run_karaoke(stem_dir / "vocals.flac", Path(tmp) / "karaoke",
                                         config.models.karaoke_model, _model_dir(config))
            vocals_dir = Path(vocals_out).parent
            shutil.copyfile(stem_dir / "vocals.flac", vocals_dir / "vocals.all.flac")
            shutil.copyfile(backing, vocals_dir / "backing.flac")
            shutil.copyfile(lead, vocals_out)
            no_vocals = Path(tmp) / "instrumental_with_backing.flac"
            _mix(stem_dir / "no_vocals.flac", backing, no_vocals)
        elif mode == "demucs":
            shutil.copyfile(stem_dir / "vocals.flac", vocals_out)

        nx_text = ""
        if no_extract_file is not None and Path(no_extract_file).exists():
            nx_text = Path(no_extract_file).read_text(encoding="utf-8")

        if supplied_instrumental:
            src = _resolve_instrumental_source(supplied_instrumental, Path(tmp))
            shutil.copyfile(src, instrumental_out)
            if nx_text.strip():
                print("[no_extract] no_extract.txt ignored (supplied instrumental "
                      "used as-is).")
            return

        if nx_text.strip():
            import soundfile as sf
            from karaoke import no_extract as nx
            song_data, sr = sf.read(str(song))
            try:
                intervals = nx.parse_intervals(nx_text, duration=len(song_data) / sr)
            except ValueError as e:
                # Malformed line / bad time / start>=end: don't crash after the
                # expensive separation — warn and ship the plain instrumental.
                print(f"[no_extract] could not read no_extract.txt: {e}")
                print("[no_extract] no spans applied - fix the file and re-run "
                      "`separate --force`.")
                intervals = []
            if intervals:
                instr, _ = sf.read(str(no_vocals))
                m = min(len(instr), len(song_data))
                spliced = nx.splice_original(instr[:m], song_data[:m], sr, intervals)
                # FLAC is integer-only; the stems are PCM_16 (Demucs --flac).
                sf.write(str(instrumental_out), spliced, sr, subtype="PCM_16")
                print(f"[no_extract] original mix kept over {len(intervals)} span(s): "
                      + ", ".join(f"{_mmss(s)}-{_mmss(e)}" for s, e in intervals))
                return
        shutil.copyfile(no_vocals, instrumental_out)
