# -*- coding: utf-8 -*-
"""Unit tests for src/graph_builder.py helpers -- slugs, snippets, and the
key relationship-detection regexes (offline, deterministic)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from structure import graph_builder as GB  # noqa: E402


# --- slug / snippet ------------------------------------------------------------

def test_slug_slashes_punctuation_collapse():
    assert GB._slug("  Energy System Operator  (ESO)!! ") == "energy_system_operator_eso"
    assert GB._slug("ACME-CORP / 2019") == "acme_corp_2019"
    assert GB._slug("already_clean") == "already_clean"


def test_snippet_collapses_whitespace_and_caps_length():
    content = "before   \n\nafter text here"
    seg = GB._snippet(content, len("before   \n\n"), len(content))
    assert seg == "after text here"
    long = "a" * (GB.SNIPPET_CHARS + 50)
    assert len(GB._snippet(long, 0, len(long))) == GB.SNIPPET_CHARS


# --- relationship regexes ------------------------------------------------------

def test_amends_captures_instrument_number():
    assert GB.AMENDS.search("It amends Regulation (EU) 2019/944 as listed").group(1) == "2019/944"
    assert GB.AMENDS.search("It was amended by Directive (EU) 2018/2001").group(1) == "2018/2001"
    assert GB.AMENDS.search("no amending here") is None


def test_article_ref_finds_numbers_and_subparagraphs():
    found = GB.ARTICLE_REF.findall("Article 2 and Articles 5(2) to 9")
    assert "2" in found and "5" in found


def test_apply_anchor_matches_scope_phrases():
    text = ("This Directive applies to the market. "
            "It shall apply in all states, addressed to the providers.")
    hits = [m.group(0).lower() for m in GB.APPLY_ANCHOR.finditer(text)]
    assert any("applies to" in h for h in hits)
    assert any("shall apply in" in h for h in hits)
    assert any("addressed to" in h for h in hits)
    # no false positives in plain prose
    assert list(GB.APPLY_ANCHOR.finditer("a completely neutral sentence")) == []


def test_entity_matching_returns_best_label():
    assert GB._match_entity("is addressed to the market operators") == "market operators"
    assert GB._match_entity("the aggregators and end users") is not None
    assert GB._match_entity("no recognisable entity here") is None


def test_kind_constants_are_stable():
    assert GB.KIND_CROSS == "CROSS_REFERENCES"
    assert GB.KIND_AMENDS == "AMENDS"
    assert GB.KIND_DEFINED == "DEFINED_IN"
    assert GB.KIND_APPLIES == "APPLIES_TO"


def test_table_char_regions_no_false_positive_on_prose():
    content = "no tables here, just prose.\n\nmore prose line\n"
    regions = GB._table_char_regions(content)
    assert regions == []
