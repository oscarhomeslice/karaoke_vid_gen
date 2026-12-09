"""Background job runner for the local web UI.

The model stack (Demucs, Whisper) is CPU/GPU heavy, so jobs run one at a time on
a single worker thread, in the order they were queued. Each job is a list of
pipeline steps; the UI polls the job for per-step status and wall time.
"""
from __future__ import annotations

import io
import re
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from karaoke import pipeline
from karaoke.config import Config
from karaoke.metadata import TrackMeta
from karaoke.paths import SongPaths

# Characters that are unsafe in a folder name on macOS/Windows, or that would let
# a name escape the songs directory.
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')

STEP_LABELS = {
    "acquire": "Get audio",
    "separate": "Split vocals",
    "lyrics": "Lyrics",
    "align": "Time lyrics",
    "render": "Render video",
}


def folder_name(artist: str, title: str) -> str:
    """"Artist - Title" with unsafe characters removed; the pipeline reads the
    title card back from this name, so keep the " - " separator."""
    def clean(s: str) -> str:
        s = _UNSAFE.sub("", s or "")
        s = re.sub(r"\s+", " ", s).strip().strip(".")
        return s
    a, t = clean(artist), clean(title)
    if not a or not t:
        raise ValueError("artist and title are both required")
    return f"{a} - {t}"


def resolve_song(songs_dir: Path, name: str) -> SongPaths:
    """The SongPaths for an existing-or-new song folder directly inside
    songs_dir. Rejects names that would point anywhere else."""
    if not name or name != name.strip() or _UNSAFE.search(name) or name in (".", ".."):
        raise ValueError(f"invalid song name: {name!r}")
    root = (Path(songs_dir) / name).resolve()
    if root.parent != Path(songs_dir).resolve():
        raise ValueError(f"invalid song name: {name!r}")
    return SongPaths(root=root)


@dataclass
class Step:
    name: str
    status: str = "pending"          # pending | running | done | skipped | error
    seconds: Optional[float] = None

    def to_dict(self) -> dict:
        return {"name": self.name, "label": STEP_LABELS.get(self.name, self.name),
                "status": self.status,
                "seconds": None if self.seconds is None else round(self.seconds, 1)}


@dataclass
class Job:
    song: str
    kind: str                         # full | retime | render
    steps: List[Step]
    params: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    status: str = "queued"            # queued | running | done | error | needs_lyrics
    error: Optional[str] = None
    log: List[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def to_dict(self, position: Optional[int] = None) -> dict:
        return {"id": self.id, "song": self.song, "kind": self.kind,
                "status": self.status, "error": self.error,
                "steps": [s.to_dict() for s in self.steps],
                "queue_position": position,
                "log": self.log[-40:]}


STEPS_BY_KIND = {
    "full": ["acquire", "separate", "lyrics", "align", "render"],
    "retime": ["align", "render"],
    "render": ["render"],
}


class _LogTee(io.TextIOBase):
    """stdout replacement that copies the pipeline's printed progress into the
    running job's log (and still echoes it to the real terminal)."""

    def __init__(self, runner: "JobRunner", real):
        self.runner, self.real = runner, real

    def write(self, s: str) -> int:
        self.real.write(s)
        job = self.runner.current
        if job is not None and threading.current_thread() is self.runner.thread:
            for part in s.replace("\r", "\n").split("\n"):
                part = part.strip()
                if part:
                    job.log.append(part)
        return len(s)

    def flush(self):
        self.real.flush()


class JobRunner:
    def __init__(self, cfg: Config, songs_dir: Path):
        self.cfg = cfg
        self.songs_dir = Path(songs_dir)
        self.jobs: List[Job] = []
        self.current: Optional[Job] = None
        self._cv = threading.Condition()
        self.thread = threading.Thread(target=self._loop, name="karaoke-jobs",
                                       daemon=True)
        self._started = False

    # --- queue -----------------------------------------------------------

    def start(self):
        if not self._started:
            self._started = True
            sys.stdout = _LogTee(self, sys.stdout)
            self.thread.start()

    def submit(self, song: str, kind: str, **params) -> Job:
        if kind not in STEPS_BY_KIND:
            raise ValueError(f"unknown job kind {kind!r}")
        with self._cv:
            existing = self.active_job(song)
            if existing is not None:
                raise RuntimeError(f"'{song}' already has a job {existing.status}")
            job = Job(song=song, kind=kind, params=params,
                      steps=[Step(n) for n in STEPS_BY_KIND[kind]])
            self.jobs.append(job)
            self._cv.notify()
            return job

    def active_job(self, song: str) -> Optional[Job]:
        return next((j for j in self.jobs if j.song == song and j.active), None)

    def latest_job(self, song: str) -> Optional[Job]:
        for j in reversed(self.jobs):
            if j.song == song:
                return j
        return None

    def queue_position(self, job: Job) -> Optional[int]:
        if job.status != "queued":
            return None
        queued = [j for j in self.jobs if j.status == "queued"]
        return queued.index(job) + 1

    def _next(self) -> Job:
        with self._cv:
            while True:
                job = next((j for j in self.jobs if j.status == "queued"), None)
                if job is not None:
                    job.status = "running"
                    self.current = job
                    return job
                self._cv.wait()

    def _loop(self):
        while True:
            job = self._next()
            try:
                self.run(job)
            finally:
                self.current = None
                job.finished = time.time()

    # --- execution -------------------------------------------------------

    def run(self, job: Job):
        """Run every step of ``job`` in order. Steps whose output already exists
        are reported as skipped (the pipeline's own caching)."""
        sp = resolve_song(self.songs_dir, job.song)
        actions: Dict[str, Callable[[], Optional[str]]] = {
            "acquire": lambda: self._acquire(sp, job),
            "separate": lambda: self._separate(sp, job),
            "lyrics": lambda: self._lyrics(sp),
            "align": lambda: self._align(sp, job),
            "render": lambda: self._render(sp),
        }
        for step in job.steps:
            step.status = "running"
            t0 = time.monotonic()
            try:
                outcome = actions[step.name]()
            except Exception as e:                       # surface, don't crash the worker
                step.status = "error"
                step.seconds = time.monotonic() - t0
                job.status = "error"
                job.error = f"{STEP_LABELS.get(step.name, step.name)} failed: {e}"
                job.log.extend(traceback.format_exc().strip().splitlines()[-6:])
                return
            step.seconds = time.monotonic() - t0
            if outcome == "needs_lyrics":
                step.status = "error"
                job.status = "needs_lyrics"
                job.error = ("No lyrics found online. Paste them below and press "
                             "Continue.")
                return
            step.status = outcome or "done"
        job.status = "done"

    def _acquire(self, sp: SongPaths, job: Job) -> Optional[str]:
        if sp.song.exists():
            return "skipped"
        source = job.params.get("source")
        if not source:
            raise ValueError("no audio file or link was given")
        pipeline.run_acquire(source, sp, self.cfg)
        return None

    def _separate(self, sp: SongPaths, job: Job) -> Optional[str]:
        if sp.instrumental.exists() and sp.vocals.exists():
            return "skipped"
        pipeline.run_separate(sp, self.cfg, job.params.get("instrumental"))
        return None

    def _lyrics(self, sp: SongPaths) -> Optional[str]:
        if sp.lyrics_txt.exists() and sp.lyrics_txt.read_text(encoding="utf-8").strip():
            return "skipped"
        meta = pipeline.resolve_song_meta(sp, None)
        pipeline.run_lyrics(sp, meta)
        if not (sp.lyrics_txt.exists() and sp.lyrics_txt.read_text(encoding="utf-8").strip()):
            return "needs_lyrics"
        return None

    def _align(self, sp: SongPaths, job: Job) -> Optional[str]:
        force = job.kind == "retime"
        if sp.timing_json.exists() and not force:
            return "skipped"
        pipeline.run_align(sp, self.cfg, force=True)
        return None

    def _render(self, sp: SongPaths) -> Optional[str]:
        from karaoke import preflight
        findings = preflight.run_preflight(sp, self.cfg, context="render")
        if any(f.code == "line_too_wide" for f in findings):
            pipeline.run_split(sp, self.cfg)          # wrap long lines, as the CLI advises
            findings = preflight.run_preflight(sp, self.cfg, context="render")
        errors = [f for f in findings if f.severity == preflight.ERROR]
        if errors:
            raise ValueError("; ".join(f"{f.code}: {f.message}" for f in errors))
        pipeline.run_render(sp, self.cfg, force=True, full=True)
        return None
