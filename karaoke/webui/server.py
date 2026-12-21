"""Local web UI for the karaoke pipeline: `karaoke ui`.

Binds to 127.0.0.1 only. One page (static/index.html) talks to the JSON API
below; long-running work goes through the single-worker JobRunner.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from karaoke import themes
from karaoke.config import Config
from karaoke.metadata import parse_folder_name
from karaoke.paths import SongPaths
from karaoke.timing import Line, Timing
from karaoke.webui.jobs import JobRunner, folder_name, resolve_song

STATIC = Path(__file__).parent / "static"
VIDEOS = {"karaoke": "karaoke.mp4", "review": "karaoke.review.mp4"}
AUDIO = {"song": "song.flac", "vocals": "vocals.flac"}   # for the word editor
ENVELOPE_HOP = 0.02    # seconds per value of the vocal envelope the word editor draws
AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".mp4",
              ".mov", ".webm", ".mkv"}


class LyricsIn(BaseModel):
    lyrics: str


class Edit(BaseModel):
    line: int
    start: float
    snap: bool = False


class ThemeIn(BaseModel):
    theme: str
    render: bool = True


class TimingIn(BaseModel):
    edits: List[Edit]
    render: bool = True


class WordTime(BaseModel):
    start: float
    end: float


class LineWords(BaseModel):
    line: int
    words: List[WordTime]


class WordsIn(BaseModel):
    lines: List[LineWords]
    render: bool = True


def _song_summary(sp: SongPaths, runner: JobRunner) -> dict:
    meta = parse_folder_name(sp.root.name)
    job = runner.latest_job(sp.root.name)
    if job is not None and job.active:
        state = job.status
    elif job is not None and job.status in ("error", "needs_lyrics"):
        state = job.status
    elif sp.output_mp4.exists():
        state = "ready"
    else:
        state = "incomplete"
    return {"name": sp.root.name, "artist": meta.artist, "title": meta.title,
            "state": state, "modified": sp.root.stat().st_mtime}


def _save_upload(upload: UploadFile, dest_dir: Path, stem: str) -> Path:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in AUDIO_EXTS:
        raise HTTPException(400, f"unsupported file type '{ext or upload.filename}'")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{stem}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def apply_timing_edits(timing: Timing, edits: List[Edit], vocals: Path) -> Timing:
    """Move each edited line so it starts at the given time. ``snap`` edits (a
    tap against the playing video) are snapped onto the nearest sung onset in the
    vocal stem first, exactly like `karaoke nudge --shift`; plain nudges are
    applied as given."""
    from karaoke import nudge as nudge_mod
    from karaoke.onsets import load_env, snap_to_onset
    env = None   # the vocal stem, decoded once per save (not once per tapped line)
    for e in edits:
        if not 0 <= e.line < len(timing.lines):
            raise ValueError(f"no line {e.line}")
        start = max(0.0, e.start)
        if e.snap and vocals.exists():
            if env is None:
                env = load_env(vocals)
            start = snap_to_onset(env[0], env[1], start, env[2], window=0.75)
        timing = nudge_mod.shift_line(timing, e.line, start)
    # A line moved earlier would otherwise overlap the one before it (or one
    # moved later the one after), which the render refuses: squeeze to fit.
    return nudge_mod.fit_neighbours(timing, [e.line for e in edits])


def apply_word_edits(timing: Timing, edits: List[LineWords]) -> Timing:
    """Set every word's start/end on the edited lines (from the word editor).
    The words themselves never change: each edit must give one time pair per
    word, in order, inside the line. Raises ValueError on a bad edit."""
    lines = list(timing.lines)
    for e in edits:
        if not 0 <= e.line < len(lines):
            raise ValueError(f"no line {e.line}")
        old = lines[e.line].words
        if len(e.words) != len(old):
            raise ValueError(f"line {e.line} has {len(old)} words, got {len(e.words)} times")
        prev = 0.0
        for k, wt in enumerate(e.words):
            if wt.start < 0 or wt.end < wt.start:
                raise ValueError(f"'{old[k].text}' (line {e.line}) ends before it starts")
            if wt.start < prev - 1e-6:
                raise ValueError(f"'{old[k].text}' (line {e.line}) starts before the word before it")
            prev = wt.start
        lines[e.line] = Line(words=[w.retimed(round(wt.start, 3), round(wt.end, 3))
                                    for w, wt in zip(old, e.words)],
                             wrap=lines[e.line].wrap)
    return Timing(lines=lines)


def vocal_envelope(vocals: Path, hop: float = ENVELOPE_HOP) -> List[int]:
    """Loudness of the vocal stem, one 0-100 value per ``hop`` seconds, so the
    word editor can draw where the singer holds a note. Peak-normalised on a
    square-root scale (quiet syllables stay visible)."""
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(str(vocals), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n = max(1, int(round(hop * sr)))
    frames = y[: len(y) // n * n].reshape(-1, n)
    if not len(frames):
        return []
    env = np.sqrt(np.sqrt(np.mean(frames ** 2, axis=1)))
    peak = float(np.percentile(env, 99.5)) or 1.0
    return [int(v) for v in np.clip(env / peak * 100, 0, 100).round()]


def order_errors(timing: Timing) -> List[str]:
    """The render's own line-order/shape errors for this timing, checked before
    saving so a bad save can't leave the song unrenderable."""
    import json
    from karaoke import preflight
    return [f.message for f in preflight.check_timing_semantics(
                json.loads(timing.to_json()), [])
            if f.severity == preflight.ERROR]


def create_app(cfg: Config, songs_dir: Path, *, start_worker: bool = True) -> FastAPI:
    songs_dir = Path(songs_dir)
    songs_dir.mkdir(parents=True, exist_ok=True)
    runner = JobRunner(cfg, songs_dir)
    if start_worker:
        runner.start()
    app = FastAPI(title="Karaoke video maker", docs_url=None, redoc_url=None)
    app.state.runner = runner

    def song_or_404(name: str) -> SongPaths:
        try:
            sp = resolve_song(songs_dir, name)
        except ValueError:
            raise HTTPException(404, "no such song")
        if not sp.root.is_dir():
            raise HTTPException(404, "no such song")
        return sp

    def submit(name: str, kind: str, **params):
        try:
            return runner.submit(name, kind, **params)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/themes")
    def list_themes():
        return themes.catalogue(cfg)

    @app.get("/api/songs")
    def list_songs():
        rows = [_song_summary(SongPaths(root=p), runner)
                for p in songs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        rows.sort(key=lambda r: r["modified"], reverse=True)
        return rows

    @app.post("/api/songs")
    def create_song(artist: str = Form(...), title: str = Form(...),
                    url: str = Form(""), lyrics: str = Form(""),
                    theme: str = Form(themes.DEFAULT),
                    audio: Optional[UploadFile] = File(None),
                    instrumental: Optional[UploadFile] = File(None)):
        try:
            name = folder_name(artist, title)
            sp = resolve_song(songs_dir, name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if sp.song.exists():
            raise HTTPException(409, f"'{name}' already exists — open it from the list")
        has_audio = audio is not None and bool(audio.filename)
        if not has_audio and not url.strip():
            raise HTTPException(400, "add an audio file or a YouTube link")
        if not themes.is_known(theme):
            raise HTTPException(400, f"unknown theme '{theme}'")
        sp.ensure()
        themes.write(sp, theme)
        params = {}
        upload_dir = sp.root / "_upload"
        params["source"] = (str(_save_upload(audio, upload_dir, "audio")) if has_audio
                            else url.strip())
        if instrumental is not None and instrumental.filename:
            params["instrumental"] = str(_save_upload(instrumental, upload_dir,
                                                      "instrumental"))
        if lyrics.strip():
            sp.lyrics_txt.write_text(lyrics.strip() + "\n", encoding="utf-8")
        submit(name, "full", **params)
        return {"name": name}

    @app.get("/api/songs/{name}")
    def song_detail(name: str):
        sp = song_or_404(name)
        meta = parse_folder_name(sp.root.name)
        job = runner.latest_job(name)
        lines = []
        if sp.timing_json.exists():
            try:
                timing = Timing.from_json(sp.timing_json.read_text(encoding="utf-8"))
                lines = [{"i": i, "start": round(ln.start, 3), "end": round(ln.end, 3),
                          "text": ln.text, "wrap": ln.wrap,
                          "words": [{"text": w.text, "start": round(w.start, 3),
                                     "end": round(w.end, 3), "bg": w.bg}
                                    for w in ln.words]}
                         for i, ln in enumerate(timing.lines)]
            except Exception:
                lines = []
        videos = {k: int(p.stat().st_mtime) for k, f in VIDEOS.items()
                  if (p := sp.root / f).exists()}
        return {
            "name": name, "artist": meta.artist, "title": meta.title,
            "path": str(sp.root),
            "summary": _song_summary(sp, runner),
            "has": {"audio": sp.song.exists(), "stems": sp.instrumental.exists(),
                    "lyrics": sp.lyrics_txt.exists() and bool(
                        sp.lyrics_txt.read_text(encoding="utf-8").strip()),
                    "timing": sp.timing_json.exists()},
            "lyrics": (sp.lyrics_txt.read_text(encoding="utf-8")
                       if sp.lyrics_txt.exists() else ""),
            "lines": lines,
            "theme": themes.read(sp),
            "videos": videos,
            "audio": {k: int(p.stat().st_mtime) for k, f in AUDIO.items()
                      if (p := sp.root / f).exists()},
            "job": job.to_dict(runner.queue_position(job)) if job else None,
        }

    @app.post("/api/songs/{name}/lyrics")
    def save_lyrics(name: str, body: LyricsIn):
        sp = song_or_404(name)
        if runner.active_job(name):
            raise HTTPException(409, "wait for the current job to finish")
        text = body.lyrics.strip()
        if not text:
            raise HTTPException(400, "lyrics are empty")
        sp.lyrics_txt.write_text(text + "\n", encoding="utf-8")
        # With stems and a timing already there, new words need a fresh timing.
        kind = "retime" if (sp.timing_json.exists() and sp.vocals.exists()) else "full"
        submit(name, kind)
        return {"ok": True, "job": kind}

    @app.post("/api/songs/{name}/continue")
    def continue_song(name: str):
        song_or_404(name)
        submit(name, "full")
        return {"ok": True}

    @app.post("/api/songs/{name}/timing")
    def save_timing(name: str, body: TimingIn):
        sp = song_or_404(name)
        if runner.active_job(name):
            raise HTTPException(409, "wait for the current job to finish")
        if not sp.timing_json.exists():
            raise HTTPException(400, "this song has no timing yet")
        original = sp.timing_json.read_text(encoding="utf-8")
        try:
            timing = apply_timing_edits(Timing.from_json(original), body.edits, sp.vocals)
        except ValueError as e:
            raise HTTPException(400, str(e))
        problems = order_errors(timing)
        if problems:
            raise HTTPException(400, "Not saved: " + "; ".join(problems))
        sp.timing_json.with_suffix(".json.bak").write_text(original, encoding="utf-8")
        sp.timing_json.write_text(timing.to_json(), encoding="utf-8")
        if body.render:
            submit(name, "render")
        return {"ok": True}

    @app.post("/api/songs/{name}/words")
    def save_words(name: str, body: WordsIn):
        """Word-level timing from the word editor: every word of each edited
        line gets the times given. Same backup / order check as save_timing."""
        sp = song_or_404(name)
        if runner.active_job(name):
            raise HTTPException(409, "wait for the current job to finish")
        if not sp.timing_json.exists():
            raise HTTPException(400, "this song has no timing yet")
        original = sp.timing_json.read_text(encoding="utf-8")
        try:
            timing = apply_word_edits(Timing.from_json(original), body.lines)
        except ValueError as e:
            raise HTTPException(400, str(e))
        problems = order_errors(timing)
        if problems:
            raise HTTPException(400, "Not saved: " + "; ".join(problems))
        sp.timing_json.with_suffix(".json.bak").write_text(original, encoding="utf-8")
        sp.timing_json.write_text(timing.to_json(), encoding="utf-8")
        if body.render:
            submit(name, "render")
        return {"ok": True}

    envelopes: dict = {}   # (song, vocals mtime) -> envelope, computed once

    @app.get("/api/songs/{name}/envelope")
    def envelope(name: str):
        sp = song_or_404(name)
        if not sp.vocals.exists():
            raise HTTPException(404, "no vocal stem yet")
        key = (name, sp.vocals.stat().st_mtime)
        if key not in envelopes:
            envelopes[key] = vocal_envelope(sp.vocals)
        return {"hop": ENVELOPE_HOP, "values": envelopes[key]}

    @app.post("/api/songs/{name}/theme")
    def set_theme(name: str, body: ThemeIn):
        sp = song_or_404(name)
        if not themes.is_known(body.theme):
            raise HTTPException(400, f"unknown theme '{body.theme}'")
        if runner.active_job(name):
            raise HTTPException(409, "wait for the current job to finish")
        themes.write(sp, body.theme)
        rendered = body.render and sp.timing_json.exists()
        if rendered:
            submit(name, "render")
        return {"ok": True, "render": rendered}

    @app.post("/api/songs/{name}/render")
    def render(name: str):
        song_or_404(name)
        submit(name, "render")
        return {"ok": True}

    @app.post("/api/songs/{name}/reveal")
    def reveal(name: str):
        sp = song_or_404(name)
        target = sp.output_mp4 if sp.output_mp4.exists() else sp.root
        subprocess.run(["open", "-R", str(target)], check=False)
        return {"ok": True}

    @app.get("/media/{name}/{kind}")
    def media(name: str, kind: str):
        sp = song_or_404(name)
        if kind in AUDIO and (sp.root / AUDIO[kind]).exists():
            return FileResponse(sp.root / AUDIO[kind], media_type="audio/flac")
        if kind not in VIDEOS or not (sp.root / VIDEOS[kind]).exists():
            raise HTTPException(404, "no such video")
        return FileResponse(sp.root / VIDEOS[kind], media_type="video/mp4")

    return app
