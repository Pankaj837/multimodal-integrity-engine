"""Vector index self-exclusion, boilerplate rule, lexical metrics, scoring."""

import numpy as np

from integrity.boilerplate import mark_boilerplate, required_documents
from integrity.config import BoilerplateConfig, MatchingConfig, RiskConfig
from integrity.indexer import VectorIndex
from integrity.matching import classify_match, lexical_scores
from integrity.models import Block, Document
from integrity.scoring import coverage_percentage, risk_level
from integrity.segmentation import blocks_to_sentences


def _unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_inner_product_on_unit_vectors_is_cosine():
    vectors = _unit([[1, 0], [1, 1], [0, 1]])
    index = VectorIndex(2)
    index.add(vectors, np.array([0, 1, 2]))
    hits = index.search(vectors[:1], k=3)[0]
    assert [h[0] for h in hits] == [0, 1, 2]
    assert np.isclose(hits[1][1], np.cos(np.pi / 4), atol=1e-6)


def test_search_excludes_every_vector_of_the_query_document():
    # Document 0 owns three near-identical vectors (overlapping chunks); without
    # document-level exclusion they would fill the whole top-3.
    vectors = _unit([[1, 0.00], [1, 0.01], [1, 0.02], [0.8, 0.6], [0, 1]])
    owners = np.array([0, 0, 0, 1, 2])
    index = VectorIndex(2)
    index.add(vectors, owners)
    hits = index.search(vectors[:1], k=3, query_owners=np.array([0]))[0]
    assert [owners[h[0]] for h in hits] == [1, 2]  # only other documents, best first
    assert all(owners[h[0]] != 0 for h in hits)


def test_range_search_includes_exact_threshold():
    vectors = _unit([[1, 0], [0.9, np.sqrt(1 - 0.81)]])
    index = VectorIndex(2)
    index.add(vectors, np.array([0, 1]))
    hits = index.range_search(vectors[:1], 0.9)[0]
    assert {h[0] for h in hits} == {0, 1}


def test_hnsw_index_returns_the_same_neighbours_of_other_documents():
    rng = np.random.default_rng(0)
    vectors = _unit(rng.normal(size=(200, 16)))
    flat, hnsw = VectorIndex(16, "flat"), VectorIndex(16, "hnsw")
    owners = np.arange(200) // 4  # four vectors per document
    flat.add(vectors, owners)
    hnsw.add(vectors, owners)
    query, query_owners = vectors[:40], owners[:40]
    exact, approximate = (index.search(query, 5, query_owners) for index in (flat, hnsw))
    assert all(owners[j] != own for hits, own in zip(approximate, query_owners) for j, _ in hits)
    found = [len({j for j, _ in a} & {j for j, _ in b}) for a, b in zip(exact, approximate)]
    assert sum(found) >= 0.95 * 5 * len(query)


def _docs_with_shared_sentence(n_docs, shared_in):
    documents = []
    for d in range(n_docs):
        text = f"Unique analysis number {d} about a completely different matter here."
        if d in shared_in:
            text = "This is the official case prompt that every team copies verbatim. " + text
        document = Document(doc_id=f"d{d}.txt", path="", file_type="txt")
        document.sentences = blocks_to_sentences([Block(text)], d, 6)
        documents.append(document)
    return documents


def _fake_embeddings(documents):
    keys, rows = [], []
    for d, document in enumerate(documents):
        for s in document.sentences:
            keys.append((d, s.index))
            vec = np.zeros(32, dtype=np.float32)
            vec[0 if "official case prompt" in s.text else 1 + d] = 1.0
            rows.append(vec)
    return keys, np.stack(rows)


def test_boilerplate_needs_min_documents():
    cfg = BoilerplateConfig(min_documents=3, min_document_fraction=0.0)
    two = _docs_with_shared_sentence(6, {0, 1})
    mark_boilerplate(two, *_fake_embeddings(two), cfg)
    assert not any(s.boilerplate for d in two for s in d.sentences)  # 2 docs = possible collusion

    five = _docs_with_shared_sentence(6, {0, 1, 2, 3, 4})
    mark_boilerplate(five, *_fake_embeddings(five), cfg)
    flagged = [s for d in five for s in d.sentences if s.boilerplate]
    assert len(flagged) == 5 and all(s.boilerplate_docs == 5 for s in flagged)
    assert not any(s.boilerplate for s in five[5].sentences)


def test_boilerplate_threshold_scales_with_corpus():
    cfg = BoilerplateConfig(min_documents=3, min_document_fraction=0.10)
    assert required_documents(cfg, 15) == 3
    assert required_documents(cfg, 10_000) == 1_000


def test_lexical_scores_and_match_types():
    cfg = MatchingConfig()
    j, lev = lexical_scores("Margins fell 4.2% in Q3.", "margins fell 4.2 % in q3")
    assert j == 1.0 and lev == 1.0
    j, lev = lexical_scores("The firm bought cooking oil at market rates.",
                            "The company purchased edible oil on the spot market.")
    assert j < 0.5 and lev < 0.7
    assert classify_match(0.95, cfg) == "verbatim"
    assert classify_match(0.75, cfg) == "near_verbatim"
    assert classify_match(0.30, cfg) == "paraphrase"


def test_merge_window_aligns_one_sentence_to_two_source_sentences():
    """A copier merged two source sentences into one (failure F4 in EVALUATION.md)."""
    from integrity.matching import Collection, best_lexical_window

    def collection(texts):
        document = Document(doc_id="d", path="", file_type="txt")
        document.sentences = blocks_to_sentences([Block(" ".join(texts))], 0, 3)
        keys = [(0, s.index) for s in document.sentences]
        return Collection([document], keys, _unit(np.eye(len(keys), 8)), [], np.zeros((0, 8), np.float32))

    source = collection([
        "Gross margin is the difference between revenue and cost of goods sold, divided by revenue.",
        "Gross margin is expressed as a percentage.",
        "It is a kind of profit margin used by analysts.",
    ])
    query = collection(["Gross margin is the difference between revenue and the cost of goods sold, "
                        "divided by revenue, and it is always expressed as a percentage."])
    levenshtein, rows = best_lexical_window(query, source, 0, 0)
    assert rows == [0, 1] and levenshtein >= 0.75


def test_coverage_is_word_weighted_and_handles_empty_documents():
    document = Document(doc_id="x", path="", file_type="txt")
    document.sentences = blocks_to_sentences(
        [Block("One two three four five six. Seven eight nine ten eleven twelve thirteen fourteen.")], 0, 6
    )
    assert coverage_percentage(document, [0]) == round(100 * 6 / 14, 1)
    empty = Document(doc_id="y", path="", file_type="txt")
    assert coverage_percentage(empty, []) == 0.0


def test_risk_levels():
    cfg = RiskConfig()
    assert risk_level(35.0, 0.0, 5.0, "normal", cfg) == "HIGH"
    assert risk_level(12.0, 0.0, 5.0, "normal", cfg) == "MEDIUM"
    assert risk_level(0.0, 0.0, 90.0, "normal", cfg) == "HIGH"
    assert risk_level(0.0, 0.0, 90.0, "low", cfg) == "MEDIUM"  # unreliable AI signal is capped
    assert risk_level(0.0, 0.0, None, "n/a", cfg) == "LOW"


def test_corrupt_embedding_cache_is_rebuilt_not_fatal(tmp_path):
    from integrity.reference import cached_encode, corpus_fingerprint

    texts = ["first sentence", "second sentence"]
    calls = []

    def encode(batch):
        calls.append(len(batch))
        return np.ones((len(batch), 4), dtype=np.float32)

    cache = tmp_path / f"ref_{corpus_fingerprint('m', texts)}.npy"
    for damaged in (b"not a numpy file", b""):
        cache.write_bytes(damaged)  # e.g. a run killed while writing the cache
        assert cached_encode(tmp_path, "ref", "m", texts, encode).shape == (2, 4)
    assert calls == [2, 2]
    assert cached_encode(tmp_path, "ref", "m", texts, encode).shape == (2, 4)  # valid cache is reused
    assert calls == [2, 2] and not list(tmp_path.glob("*.partial"))


def test_context_match_keeps_the_strongest_sentence_not_the_first():
    """Two related target chunks propose different sentences for one query sentence."""
    from integrity.matching import Collection, find_sentence_pairs
    from integrity.models import Chunk

    def collection(texts, sentence_vectors, chunk_groups, chunk_vectors):
        document = Document(doc_id="d", path="", file_type="txt")
        document.sentences = blocks_to_sentences([Block(t) for t in texts], 0, 3)
        document.chunks = [Chunk(0, i, ids, "", 0) for i, ids in enumerate(chunk_groups)]
        keys = [(0, s.index) for s in document.sentences]
        return Collection([document], keys, _unit(sentence_vectors), [(0, i) for i in range(len(chunk_groups))],
                          _unit(chunk_vectors))

    query = collection(["Kestrel should hedge edible oil purchases for the next season."],
                       [[1, 0, 0, 0]], [[0]], [[0, 0, 0, 1]])
    target = collection(["Store audits in the two northern regions found empty shelves on most weekday mornings.",
                         "Kestrel ought to lock in edible oil prices for the coming season."],
                        [[0.65, 0.76, 0, 0], [0.80, 0, 0.60, 0]], [[0], [1]],
                        [[0, 0.31, 0, 0.95], [0, 0, 0.44, 0.90]])
    pair = find_sentence_pairs(query, target, MatchingConfig(), same_corpus=False)[(0, 0)]
    assert pair.method == "context" and pair.target_row == 1 and np.isclose(pair.similarity, 0.80, atol=0.01)


class _HashEmbedder:
    """Identical text -> identical unit vector; different text -> unrelated vector."""

    dim, max_seq_length = 64, 256

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts):
        import hashlib

        rows = [np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=64)
                for t in texts]
        return _unit(rows) if rows else np.zeros((0, 64), np.float32)

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]


def test_peer_search_finds_every_file_of_a_group_below_the_boilerplate_threshold(tmp_path, monkeypatch):
    """Five files share a paragraph; six would make it template text. With top_k=2
    each file must still be matched to all four others."""
    from conftest import PARAGRAPH, make_docx

    from integrity import pipeline
    from integrity.config import Config

    monkeypatch.setattr(pipeline, "Embedder", _HashEmbedder)
    for i in range(5):
        make_docx(tmp_path / f"s{i}.docx", [f"Team {i} writes its own opening sentence about pricing here.", PARAGRAPH])
    config = Config()
    config.ai.enabled, config.reference_dir, config.models.device = False, str(tmp_path / "none"), "cpu"
    config.matching.top_k = 2
    config.boilerplate.min_documents, config.boilerplate.min_document_fraction = 6, 0.0
    result = pipeline.IntegrityPipeline(config, tmp_path).run(tmp_path)
    assert [len(r.pair_coverage) for r in result.results] == [4] * 5


def _run_group(tmp_path, monkeypatch, texts, template=None):
    from conftest import make_docx

    from integrity import pipeline
    from integrity.config import Config

    monkeypatch.setattr(pipeline, "Embedder", _HashEmbedder)
    folder = tmp_path / "in"
    folder.mkdir()
    for i, paragraphs in enumerate(texts):
        make_docx(folder / f"s{i}.docx", paragraphs)
    config = Config()
    config.ai.enabled, config.reference_dir, config.models.device = False, str(tmp_path / "none"), "cpu"
    if template:
        make_docx(tmp_path / "template.docx", template)
        config.boilerplate.template_file = str(tmp_path / "template.docx")
    return pipeline.IntegrityPipeline(config, tmp_path).run(folder).results


def test_three_identical_files_are_sent_to_review_not_cleared(tmp_path, monkeypatch):
    """Three copies look like template text to the boilerplate rule; they must not come out as 0 %, LOW."""
    from conftest import PARAGRAPH

    own = ["This team writes about something else entirely and shares no sentence with anyone."]
    results = _run_group(tmp_path, monkeypatch, [[PARAGRAPH]] * 3 + [own])
    assert [r.risk for r in results] == ["MEDIUM"] * 3 + ["LOW"]
    assert [r.peer_percentage for r in results] == [None] * 3 + [0.0]
    assert "copying within a group" in results[0].reasons["shared text"]


def test_text_confirmed_by_the_template_file_is_not_sent_to_review(tmp_path, monkeypatch):
    from conftest import PARAGRAPH

    texts = [[PARAGRAPH, f"Team {i} adds this one sentence of its own about pricing."] for i in range(3)]
    results = _run_group(tmp_path, monkeypatch, texts, template=[PARAGRAPH])
    assert [r.risk for r in results] == ["LOW"] * 3


def test_file_without_anything_to_compare_has_no_score(tmp_path, monkeypatch):
    russian = "Маржа компании снизилась из-за роста цен на сырьё в каждом регионе."
    results = _run_group(tmp_path, monkeypatch, [["Kestrel Foods margin report", russian]] * 2)
    assert [(r.peer_percentage, r.risk) for r in results] == [(None, "UNPROCESSABLE")] * 2
