"""The tutorial list is read from GSAS-II's tutorialIndex.py, never a stale copy."""
import pytest

from gsas_query import sources

INDEX = '''
tutorialIndex = (
['Getting started'],
    ['StartingGSASII', 'Starting GSAS.htm', 'Starting GSAS-II', \'\'\'Intro.\'\'\'],
['Parametric sequential fitting'],
    ['SeqRefine', 'SequentialTutorial.html', '     Sequential refinement', ''],
)
'''


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def test_parse_skips_headings_and_strips_titles():
    s = sources._parse_tutorial_index(INDEX)
    assert s[0] == "GSAS-II tutorials"
    assert [x["title"] for x in s[1:]] == ["Starting GSAS-II", "Sequential refinement"]
    assert s[2]["url"] == f"{sources.BASE_URL}/SeqRefine/SequentialTutorial.html"


def test_github_copy_is_used(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(INDEX))
    assert len(sources.get_tutorial_sources()) == 3


def test_installed_copy_used_when_github_fails(monkeypatch):
    import requests

    def fail(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setattr(sources, "_installed_tutorial_index", lambda: INDEX)
    assert len(sources.get_tutorial_sources()) == 3


def test_no_stale_fallback(monkeypatch):
    import requests

    def fail(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setattr(sources, "_installed_tutorial_index", lambda: None)
    with pytest.raises(RuntimeError, match="tutorialIndex.py"):
        sources.get_tutorial_sources()
    assert not hasattr(sources, "TUTORIAL_SOURCES")
