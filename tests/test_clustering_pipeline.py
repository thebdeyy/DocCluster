"""Integration and smoke tests for modules.clustering_pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from modules.clustering_pipeline import ClusteringRunResult, run_clustering_pipeline
from modules.document_manager import parse_csv, parse_headlines, parse_txt
from modules.kmeans import INIT_FURTHEST, INIT_RANDOM


class TestClusteringPipeline:
    def test_end_to_end_with_manual_headlines_preserves_ids_and_alignment(self) -> None:
        raw_headlines = "\n".join(
            [
                "Football team wins championship tournament match in stadium",
                "Basketball team wins championship tournament final match",
                "Tennis tournament player wins championship match",
                "Stock market bank earnings report boosts investors",
                "Central bank stock market interest rate earnings report",
                "Investors stock market bond yields bank report",
            ]
        )
        docs = parse_headlines(raw_headlines)
        result = run_clustering_pipeline(
            docs,
            k=2,
            initialization=INIT_FURTHEST,
            max_iter=50,
            random_state=42,
        )

        assert isinstance(result, ClusteringRunResult)
        assert result.n_documents == len(docs) == 6
        assert result.n_features > 0
        assert result.document_ids == [d["id"] for d in docs]
        assert [d["id"] for d in result.documents] == result.document_ids
        assert result.k == 2
        assert result.initialization == INIT_FURTHEST
        assert result.converged is True
        assert len(result.sse_history) == result.n_iterations
        assert sum(c["size"] for c in result.cluster_summaries) == len(docs)

        # Sports headlines (0..2) and Finance headlines (3..5) should form 2 clean groups.
        sports_labels = {result.documents[i]["cluster"] for i in range(3)}
        finance_labels = {result.documents[i]["cluster"] for i in range(3, 6)}
        assert len(sports_labels) == 1
        assert len(finance_labels) == 1
        assert sports_labels != finance_labels

        # Every non-empty cluster has keywords and a representative document ID from the corpus.
        for summary in result.cluster_summaries:
            assert summary["size"] > 0
            assert len(summary["top_keywords"]) > 0
            assert summary["representative_doc_id"] in result.document_ids

    def test_end_to_end_with_csv_does_not_leak_category_into_features(self) -> None:
        csv_text = (
            "title,content,category\n"
            "Alpha,Solar panels generate clean electricity for homes,XYZZY_UNIQUE_CAT_ONE\n"
            "Beta,Wind turbines power renewable energy grids,XYZZY_UNIQUE_CAT_ONE\n"
            "Gamma,Database servers process cloud storage queries,XYZZY_UNIQUE_CAT_TWO\n"
            "Delta,Kubernetes clusters schedule container workloads,XYZZY_UNIQUE_CAT_TWO\n"
        )
        docs = parse_csv(csv_text, "articles.csv")
        result = run_clustering_pipeline(docs, k=2, initialization=INIT_RANDOM, random_state=7)

        vocab = set(result.vectorization.feature_names)
        assert "xyzzy_unique_cat_one" not in vocab
        assert "xyzzy_unique_cat_two" not in vocab
        # Ground-truth category is still preserved as metadata on output records.
        assert result.documents[0]["category"] == "XYZZY_UNIQUE_CAT_ONE"
        assert result.documents[2]["category"] == "XYZZY_UNIQUE_CAT_TWO"

    def test_end_to_end_with_bundled_64_article_txt_fixture(self) -> None:
        fixture = Path(__file__).resolve().parent / "doccluster_test_articles_64.txt"
        docs = parse_txt(fixture.read_text(encoding="utf-8"), fixture.name)

        assert len(docs) == 64
        result = run_clustering_pipeline(
            docs,
            k=4,
            initialization=INIT_FURTHEST,
            max_iter=100,
            random_state=42,
        )

        assert result.n_documents == 64
        assert result.k == 4
        assert result.n_features > 20
        assert result.converged is True
        assert result.final_sse <= result.sse_history[0] + 1e-9
        assert sum(item["size"] for item in result.cluster_summaries) == 64
        assert all(item["representative_doc_id"] is not None for item in result.cluster_summaries)

    def test_validation_rejects_empty_corpus_or_k_exceeding_documents(self) -> None:
        with pytest.raises(ValueError, match="At least one document"):
            run_clustering_pipeline([], k=2)

        docs = parse_headlines("Only one headline here")
        with pytest.raises(ValueError, match="Cannot create 3 clusters"):
            run_clustering_pipeline(docs, k=3)
