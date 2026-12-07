from pathlib import Path

from app.rag import SOPIndex, tokenize


def test_tokenize_adds_hangul_bigrams() -> None:
    tokens = tokenize("반품 배송비")
    assert "반품" in tokens and "배송비" in tokens
    assert "배송" in tokens and "송비" in tokens


def test_returns_chunk_is_retrieved(index: SOPIndex) -> None:
    hits = index.search("반품 배송비는 누가 부담하나요?", top_k=3)
    assert hits, "no hits"
    assert hits[0][0].doc == "01-returns"
    assert "반품 배송비" in hits[0][0].citation


def test_context_has_citation_headers(index: SOPIndex) -> None:
    context, citations = index.context("환불은 언제 입금되나요?", top_k=2, max_chars=2000)
    assert context
    assert citations
    assert any("03-billing" in citation for citation in citations)
    assert context.startswith("[")


def test_shipping_question_goes_to_shipping_doc(index: SOPIndex) -> None:
    context, citations = index.context("제주도 배송비는 얼마인가요?", top_k=2, max_chars=2000)
    assert "02-shipping" in " ".join(citations)


def test_unrelated_query_returns_nothing(index: SOPIndex) -> None:
    context, citations = index.context("화성 이주 계획은 어떻게 되나요?", top_k=3, max_chars=2000)
    assert context == "" and citations == []


def test_documents_listed(index: SOPIndex) -> None:
    docs = index.documents()
    assert {"01-returns", "02-shipping", "03-billing", "04-escalation"} <= set(docs)


def test_empty_directory_is_safe(tmp_path: Path) -> None:
    empty = SOPIndex.load(tmp_path)
    assert empty.search("아무거나", 3) == []
    assert empty.documents() == []
