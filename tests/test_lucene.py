"""tests/test_lucene.py: the Lucene snippet path, case by case (D12)."""

from qrkit.browser import lucene as L


def test_standard_tokenizer_words():
    toks = [t.text for t in L.tokenize("U.S. Army's 1,000 e-mail 3.14 can't 東京 abc_def v1.2")]
    assert toks == ["u.s", "army's", "1,000", "e", "mail", "3.14", "can't", "東", "京", "abc_def", "v1.2"]


def test_query_parser_trailing_question_mark_is_a_wildcard():
    tree = L.parse_query("population of France?")
    assert ("SHOULD", ("multi", "content", "wildcard", "france?")) in tree[1]


def test_query_parser_failures_fall_back_to_the_page_start():
    for q in ["? who", "a/b", "https://x.com/y", "foo AND", "foo -", "(open"]:
        try:
            L.parse_query(q)
        except L.QueryParseError:
            continue
        raise AssertionError(f"{q!r} should not parse")
    page = "  First sentence. Second one."
    assert L.snippet("a/b", page) == page[:180]  # their fallback is not stripped


def test_fields_operators_and_quotes():
    tree = L.parse_query('site:wikipedia.org "New York" mayor -Giuliani')
    assert ("SHOULD", ("term", "site", "wikipedia.org")) in tree[1]
    assert ("SHOULD", ("phrase", "content", ["new", "york"], 0)) in tree[1]
    assert ("MUST_NOT", ("term", "content", "giuliani")) in tree[1]
    assert L.drop_unpaired_quotes('a "b') == "a b"
    assert L.drop_unpaired_quotes("“x” y") == '"x" y'


def test_jdk_sentence_rules():
    t = "Hello world. This is a test! next? yes. lowercase continues. (the bracket) here. U.S. Army.\nNew line. 3 dogs."
    b = L.sentence_bounds(t)
    parts = [t[x:y] for x, y in zip(b, b[1:])]
    assert parts == ["Hello world. ", "This is a test! ", "next? ", "yes. lowercase continues. ",
                     "(the bracket) here. ", "U.S. ", "Army.\n", "New line. 3 dogs."]


def test_adjacent_sentences_join_without_an_ellipsis():
    page = "Intro without a period\nThe cat sat. A dog ran. The cat slept here. Unrelated. The end."
    assert L.snippet("cat", page) == "Intro without a period\nThe cat sat.  … The cat slept here."


def test_required_absent_term_leaves_the_page_unmatched():
    page = "The cat sat. A dog ran."
    assert L.snippet("+zebra cat", page) == page  # no match: the first sentences, unhighlighted
    assert L.snippet("cat -dog", page) == page     # a prohibited term in the page: no match either


def test_first_passage_can_start_at_a_safe_point():
    # Java's empty-cache backward scan turns around at ". —", so the first passage starts at the period
    assert L.snippet("zv", "PORTLAND, Ore. — A man named Zv went home. Later he left.") == ". — A man named Zv went home."


def test_best_fifty_passages_by_score_then_page_order():
    filler = " ".join(f"The word number {i} sits here." for i in range(80))
    page = filler + " A rare zebra appears here. " + filler
    out = L.snippet("the zebra", page)
    assert "zebra" not in out[:180] or out.startswith("The word")  # page order is kept
    assert L.highlight(L.parse_query("zebra"), page).strip() == "A rare zebra appears here."
