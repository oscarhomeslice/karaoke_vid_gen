from karaoke import themes
from karaoke.config import Config
from karaoke.paths import SongPaths


def test_every_theme_sets_every_colour():
    for name, t in themes.THEMES.items():
        assert set(t["colors"]) == set(themes.COLOR_KEYS), name


def test_for_song_applies_saved_theme_and_defaults_without_one(tmp_path):
    sp = SongPaths(root=tmp_path)
    cfg = Config()
    assert themes.for_song(sp, cfg) is cfg
    themes.write(sp, "forest")
    assert themes.for_song(sp, cfg).render.background == themes.THEMES["forest"]["colors"]["background"]
    themes.write(sp, "default")
    assert not sp.theme_txt.exists()


def test_unknown_theme_in_file_falls_back_to_default(tmp_path):
    sp = SongPaths(root=tmp_path)
    sp.theme_txt.write_text("bogus\n")
    assert themes.read(sp) == "default"
