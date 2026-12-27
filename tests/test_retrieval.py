from grounded_qa.ingest import chunk_document
from grounded_qa.store import DocumentStore
from tests.conftest import FAQ, HANDBOOK


def _store(tmp_path):
    store = DocumentStore(tmp_path)
    store.add(chunk_document("handbook.md", HANDBOOK))
    store.add(chunk_document("faq.md", FAQ))
    return store


def test_relevant_chunk_ranks_first(tmp_path):
    store = _store(tmp_path)
    hits = store.search("How many vacation days do employees get?", k=3)
    assert hits[0].chunk.source == "handbook.md"
    assert hits[0].chunk.section == "Vacation"
    hits = store.search("how much does the pro plan cost", k=3)
    assert hits[0].chunk.source == "faq.md"


def test_scores_are_sane(tmp_path):
    hits = _store(tmp_path).search("vacation days", k=3)
    top = hits[0]
    assert 0 < top.tfidf <= 1
    assert top.coverage == 1.0
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_index_persists_across_instances(tmp_path):
    first = _store(tmp_path).search("home office stipend", k=2)
    reloaded = DocumentStore(tmp_path)
    second = reloaded.search("home office stipend", k=2)
    assert reloaded.chunk_count > 0
    assert [h.chunk.chunk_id for h in first] == [h.chunk.chunk_id for h in second]


def test_reupload_replaces_instead_of_duplicating(tmp_path):
    store = _store(tmp_path)
    before = store.chunk_count
    store.add(chunk_document("handbook.md", HANDBOOK))
    assert store.chunk_count == before
    assert len(store.documents()) == 2


def test_remove_document(tmp_path):
    store = _store(tmp_path)
    doc_id = next(d["doc_id"] for d in store.documents() if d["source"] == "faq.md")
    assert store.remove(doc_id)
    assert not store.remove(doc_id)
    assert all(h.chunk.source != "faq.md" for h in store.search("pro plan cost", k=5))


def test_empty_store_and_stopword_query(tmp_path):
    assert DocumentStore(tmp_path).search("anything", k=3) == []
    assert _store(tmp_path).search("what is the", k=3) == []
