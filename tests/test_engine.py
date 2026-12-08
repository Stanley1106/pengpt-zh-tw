from handwrite_tc.engine import latin_runs


def words(text):
    return [[text[a:b] for a, b in run] for run in latin_runs(text)]


def test_latin_words_group_into_runs_split_by_anything_but_spaces():
    assert words("我用 AI agent，在 2026 年") == [["AI", "agent"], ["2026"]]
    assert words("「AI」走向「AI」") == [["AI"], ["AI"]]
    assert words("e-mail 與 v1.2、gpt-5/o3") == [["e-mail"], ["v1.2"], ["gpt-5/o3"]]


def test_punctuation_stays_outside_latin_words():
    assert words("agent, API. OK") == [["agent"], ["API"], ["OK"]]
    assert words("大約 3,000 字，1,2 項") == [["3,000"], ["1,2"]]
    assert words("純中文。") == []
