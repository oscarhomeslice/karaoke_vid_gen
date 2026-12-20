import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from karaoke.config import Config  # noqa: E402
from karaoke.timing import Line, Timing, Word  # noqa: E402
from karaoke.webui import jobs  # noqa: E402
from karaoke.webui.server import (  # noqa: E402
    Edit, LineWords, WordTime, apply_timing_edits, apply_word_edits, create_app, vocal_envelope)


def _timing():
    return Timing(lines=[
        Line(words=[Word("hola", 1.0, 1.4), Word("chata", 1.5, 2.0)]),
        Line(words=[Word("como", 3.0, 3.3), Word("estas", 3.4, 4.0)]),
    ])


def test_folder_name_strips_unsafe_characters():
    assert jobs.folder_name(" Celtas Cortos ", "20 de abril / 90?") == "Celtas Cortos - 20 de abril 90"


def test_folder_name_requires_both_parts():
    with pytest.raises(ValueError):
        jobs.folder_name("", "Title")
    with pytest.raises(ValueError):
        jobs.folder_name("Artist", " ? ")


@pytest.mark.parametrize("name", ["..", "../x", "a/b", "", " pad", "x\\y"])
def test_resolve_song_rejects_escaping_names(tmp_path, name):
    with pytest.raises(ValueError):
        jobs.resolve_song(tmp_path, name)


def test_resolve_song_stays_inside_songs_dir(tmp_path):
    sp = jobs.resolve_song(tmp_path, "Artist - Title")
    assert sp.root.parent == tmp_path.resolve()


def test_apply_timing_edits_shifts_whole_line_without_snap(tmp_path):
    out = apply_timing_edits(_timing(), [Edit(line=1, start=2.5)], tmp_path / "none.flac")
    assert [w.start for w in out.lines[1].words] == pytest.approx([2.5, 2.9])
    assert out.lines[1].words[-1].end == pytest.approx(3.5)
    assert out.lines[0].words[0].start == 1.0          # other lines untouched


def test_apply_timing_edits_rejects_unknown_line(tmp_path):
    with pytest.raises(ValueError):
        apply_timing_edits(_timing(), [Edit(line=9, start=1.0)], tmp_path / "none.flac")


@pytest.fixture
def client(tmp_path):
    song = tmp_path / "Celtas Cortos - 20 de abril"
    song.mkdir()
    (song / "timing.json").write_text(_timing().to_json(), encoding="utf-8")
    (song / "lyrics.txt").write_text("hola chata\ncomo estas\n", encoding="utf-8")
    app = create_app(Config(), tmp_path, start_worker=False)
    return TestClient(app), app, song


def test_list_and_detail(client):
    c, _, _ = client
    rows = c.get("/api/songs").json()
    assert [r["name"] for r in rows] == ["Celtas Cortos - 20 de abril"]
    assert rows[0]["state"] == "incomplete"
    d = c.get("/api/songs/Celtas Cortos - 20 de abril").json()
    assert d["artist"] == "Celtas Cortos" and d["title"] == "20 de abril"
    assert [ln["text"] for ln in d["lines"]] == ["hola chata", "como estas"]
    assert d["videos"] == {}


def test_unknown_and_escaping_song_are_404(client):
    c, _, _ = client
    assert c.get("/api/songs/nope").status_code == 404
    assert c.get("/api/songs/..%2F..").status_code == 404
    assert c.get("/media/Celtas Cortos - 20 de abril/karaoke").status_code == 404
    assert c.get("/media/Celtas Cortos - 20 de abril/song.flac").status_code == 404


def test_save_timing_writes_backup_and_queues_render(client):
    c, app, song = client
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/timing",
               json={"edits": [{"line": 0, "start": 0.5}], "render": True})
    assert r.status_code == 200
    saved = Timing.from_json((song / "timing.json").read_text(encoding="utf-8"))
    assert saved.lines[0].words[0].start == pytest.approx(0.5)
    assert (song / "timing.json.bak").exists()
    job = app.state.runner.latest_job(song.name)
    assert job.kind == "render" and job.status == "queued"
    # a second edit while that job waits is refused
    r2 = c.post("/api/songs/Celtas Cortos - 20 de abril/timing",
                json={"edits": [{"line": 0, "start": 0.7}]})
    assert r2.status_code == 409


def test_create_song_needs_audio_or_link(client):
    c, _, _ = client
    r = c.post("/api/songs", data={"artist": "A", "title": "B"})
    assert r.status_code == 400


def test_create_song_from_link_stores_lyrics_and_queues_full_job(client, tmp_path):
    c, app, _ = client
    r = c.post("/api/songs", data={"artist": "Die Ärzte", "title": "Schrei nach Liebe",
                                   "url": "https://youtu.be/x", "lyrics": "Du bist wirklich saudumm\n"})
    assert r.status_code == 200
    name = r.json()["name"]
    assert name == "Die Ärzte - Schrei nach Liebe"
    assert (tmp_path / name / "lyrics.txt").read_text(encoding="utf-8").startswith("Du bist")
    job = app.state.runner.latest_job(name)
    assert job.kind == "full" and job.params["source"] == "https://youtu.be/x"


def test_create_song_rejects_non_audio_upload(client):
    c, _, _ = client
    r = c.post("/api/songs", data={"artist": "A", "title": "B"},
               files={"audio": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 400


def test_runner_reports_needs_lyrics(tmp_path, monkeypatch):
    runner = jobs.JobRunner(Config(), tmp_path)
    (tmp_path / "A - B").mkdir()
    (tmp_path / "A - B" / "song.flac").write_bytes(b"x")
    (tmp_path / "A - B" / "instrumental.flac").write_bytes(b"x")
    (tmp_path / "A - B" / "vocals.flac").write_bytes(b"x")
    monkeypatch.setattr(jobs.pipeline, "resolve_song_meta", lambda sp, o: None)
    monkeypatch.setattr(jobs.pipeline, "run_lyrics", lambda sp, meta: None)
    job = runner.submit("A - B", "full")
    runner.run(job)
    assert job.status == "needs_lyrics"
    assert [s.status for s in job.steps[:2]] == ["skipped", "skipped"]
    assert job.steps[2].status == "error"


def test_moving_a_line_earlier_squeezes_the_line_before(tmp_path):
    # line 1 moved to 1.8 s overlaps line 0 (ends 2.0): line 0 is compressed to fit
    out = apply_timing_edits(_timing(), [Edit(line=1, start=1.8)], tmp_path / "none.flac")
    assert out.lines[0].start == pytest.approx(1.0)
    assert out.lines[0].end == pytest.approx(1.8)
    assert out.lines[1].start == pytest.approx(1.8)


def test_moving_a_line_later_squeezes_itself_before_the_next(tmp_path):
    t = Timing(lines=_timing().lines + [Line(words=[Word("bien", 5.0, 5.5)])])
    out = apply_timing_edits(t, [Edit(line=1, start=4.0)], tmp_path / "none.flac")
    assert out.lines[1].start == pytest.approx(4.0)
    assert out.lines[1].end == pytest.approx(5.0)


def test_moving_a_line_before_the_previous_one_is_refused(tmp_path):
    with pytest.raises(ValueError):
        apply_timing_edits(_timing(), [Edit(line=1, start=1.1)], tmp_path / "none.flac")


def test_save_timing_refuses_overlap_without_writing(client):
    c, app, song = client
    before = (song / "timing.json").read_text(encoding="utf-8")
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/timing",
               json={"edits": [{"line": 1, "start": 0.5}], "render": True})
    assert r.status_code == 400
    assert (song / "timing.json").read_text(encoding="utf-8") == before
    assert not (song / "timing.json.bak").exists()


def test_themes_listed_with_default_first(client):
    c, app, song = client
    names = [t["name"] for t in c.get("/api/themes").json()]
    assert names[0] == "default" and "neon" in names


def test_set_theme_writes_file_and_queues_render(client):
    c, app, song = client
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/theme", json={"theme": "neon"})
    assert r.status_code == 200 and r.json()["render"] is True
    assert (song / "theme.txt").read_text().strip() == "neon"
    assert c.get("/api/songs/Celtas Cortos - 20 de abril").json()["theme"] == "neon"
    job = app.state.runner.latest_job("Celtas Cortos - 20 de abril")
    assert job.kind == "render"


def test_set_unknown_theme_is_400(client):
    c, app, song = client
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/theme", json={"theme": "nope"})
    assert r.status_code == 400


def _words(line, *pairs):
    return LineWords(line=line, words=[WordTime(start=a, end=b) for a, b in pairs])


def test_apply_word_edits_sets_each_word_and_keeps_text():
    out = apply_word_edits(_timing(), [_words(0, (1.0, 1.9), (1.9, 2.0))])
    assert [(w.text, w.start, w.end) for w in out.lines[0].words] == [
        ("hola", 1.0, 1.9), ("chata", 1.9, 2.0)]
    assert out.lines[1] == _timing().lines[1]          # other lines untouched


def test_apply_word_edits_keeps_bg_and_wrap():
    t = Timing(lines=[Line(words=[Word("oh", 1.0, 1.5, bg=True), Word("yeah", 1.5, 2.0)], wrap=True)])
    out = apply_word_edits(t, [_words(0, (1.0, 1.2), (1.2, 2.0))])
    assert out.lines[0].wrap and out.lines[0].words[0].bg


@pytest.mark.parametrize("edit", [
    _words(9, (1.0, 2.0)),                       # no such line
    _words(0, (1.0, 2.0)),                       # wrong word count
    _words(0, (1.0, 0.9), (1.5, 2.0)),           # ends before it starts
    _words(0, (1.5, 1.6), (1.2, 2.0)),           # starts before the word before
])
def test_apply_word_edits_rejects_bad_edits(edit):
    with pytest.raises(ValueError):
        apply_word_edits(_timing(), [edit])


def test_detail_lists_words(client):
    c, _, _ = client
    d = c.get("/api/songs/Celtas Cortos - 20 de abril").json()
    assert d["lines"][0]["words"] == [
        {"text": "hola", "start": 1.0, "end": 1.4, "bg": False},
        {"text": "chata", "start": 1.5, "end": 2.0, "bg": False}]
    assert d["audio"] == {}


def test_save_words_writes_backup_and_queues_render(client):
    c, app, song = client
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/words",
               json={"lines": [{"line": 1, "words": [{"start": 3.0, "end": 3.8},
                                                      {"start": 3.8, "end": 4.0}]}]})
    assert r.status_code == 200
    saved = Timing.from_json((song / "timing.json").read_text(encoding="utf-8"))
    assert [(w.start, w.end) for w in saved.lines[1].words] == [(3.0, 3.8), (3.8, 4.0)]
    assert (song / "timing.json.bak").exists()
    assert app.state.runner.latest_job(song.name).kind == "render"


def test_save_words_refuses_overlap_without_writing(client):
    c, _, song = client
    before = (song / "timing.json").read_text(encoding="utf-8")
    r = c.post("/api/songs/Celtas Cortos - 20 de abril/words",    # line 0 now runs into line 1
               json={"lines": [{"line": 0, "words": [{"start": 1.0, "end": 1.5},
                                                      {"start": 1.5, "end": 3.5}]}]})
    assert r.status_code == 400
    assert (song / "timing.json").read_text(encoding="utf-8") == before


def test_audio_and_envelope(client):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    c, _, song = client
    sr = 8000
    y = np.concatenate([np.zeros(sr), 0.5 * np.sin(np.arange(sr) * 0.3)]).astype("float32")
    sf.write(song / "vocals.flac", y, sr)
    r = c.get("/media/Celtas Cortos - 20 de abril/vocals")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/flac"
    env = c.get("/api/songs/Celtas Cortos - 20 de abril/envelope").json()
    assert env["hop"] == 0.02 and len(env["values"]) == 100
    assert max(env["values"][:50]) == 0 and min(env["values"][55:]) > 50
    assert vocal_envelope(song / "vocals.flac") == env["values"]
    assert c.get("/api/songs/Celtas Cortos - 20 de abril").json()["audio"] == {"vocals": int((song / "vocals.flac").stat().st_mtime)}
