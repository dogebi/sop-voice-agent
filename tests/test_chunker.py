from app.chunker import SentenceChunker, clean


def test_splits_two_sentences() -> None:
    chunker = SentenceChunker()
    out = chunker.feed("안녕하세요. 반품 배송비 안내드릴게요.")
    assert out == ["안녕하세요.", "반품 배송비 안내드릴게요."]
    assert chunker.flush() == []


def test_waits_for_the_rest_of_a_streamed_sentence() -> None:
    chunker = SentenceChunker()
    assert chunker.feed("배송비는 4,0") == []
    assert chunker.feed("00원입니다. ") == ["배송비는 4,000원입니다."]


def test_decimal_is_not_a_sentence_end() -> None:
    chunker = SentenceChunker()
    out = chunker.feed("무게는 3.5킬로그램입니다. 다음 안내입니다.")
    assert out[0] == "무게는 3.5킬로그램입니다."


def test_abbreviation_is_not_a_sentence_end() -> None:
    chunker = SentenceChunker()
    out = chunker.feed("Mr. Smith is asking about the return window right now. ")
    assert out == ["Mr. Smith is asking about the return window right now."]


def test_korean_question_mark() -> None:
    chunker = SentenceChunker()
    out = chunker.feed("환불은 언제 되나요? 확인해 드릴게요.")
    assert out[0] == "환불은 언제 되나요?"


def test_flush_returns_trailing_text() -> None:
    chunker = SentenceChunker()
    chunker.feed("짧은 문장")
    assert chunker.flush() == ["짧은 문장"]


def test_markdown_is_stripped() -> None:
    assert clean("**중요** [반품 정책](http://x) - 안내") == "중요 반품 정책 - 안내"
