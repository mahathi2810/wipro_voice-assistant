from vagent.pipeline.chunker import SpeechChunker, speakable


def feed(chunker, text, step=3):
    out = []
    for i in range(0, len(text), step):                  # tokens arrive a few characters at a time
        out += chunker.push(text[i:i + step])
    return out + chunker.flush()


def test_first_chunk_is_short_then_sentences():
    c = SpeechChunker(first_words=4, max_words=28)
    pieces = feed(c, "The ball you are holding is red. It looks like a tennis ball to me. Anything else?")
    assert pieces[0] == "The ball you are"
    assert pieces[1] == "holding is red."
    assert pieces[2] == "It looks like a tennis ball to me."
    assert pieces[-1] == "Anything else?"


def test_first_chunk_cut_at_clause():
    c = SpeechChunker(first_words=6)
    assert feed(c, "Sure thing, here it is.")[0] == "Sure thing,"
    # a one-word clause is too short to be worth a separate synthesis call
    assert feed(SpeechChunker(first_words=6), "Sure, here it is.")[0] == "Sure, here it is."


def test_words_are_never_split():
    c = SpeechChunker(first_words=4, max_words=6)
    text = "one two three fourfourfour five six seven eight nine ten eleven twelve"
    pieces = feed(c, text, step=1)
    assert " ".join(pieces).split() == text.split()


def test_long_sentence_is_split_at_max_words():
    c = SpeechChunker(first_words=2, max_words=5)
    pieces = feed(c, "a b " + " ".join(["w"] * 12) + ".")
    assert all(len(p.split()) <= 5 for p in pieces)


def test_speakable_strips_markdown_urls_and_emoji():
    assert speakable("**Bold** and `code` - see https://x.io 😀") == "Bold and code - see a link"
    assert speakable("- first\n- second") == "first second"
