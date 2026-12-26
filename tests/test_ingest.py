from mfrules.ingest import make_chunks, split_master, split_regs


def test_master_clauses_follow_their_numbers():
    rows = [
        (8, "CHAPTER 1: OFFER DOCUMENT", True, 87),
        (8, "1.1. Filing", True, 87),
        (8, "1.1.1. The offer document shall be filed with the Board", False, 102),
        (9, "within 7 days.", False, 153),
        (9, "9.9.9. of some other circular", False, 153),
        (9, "1.1.2. Keep a copy.", False, 102),
    ]
    clauses = list(split_master(rows))
    assert [c["number"] for c in clauses] == ["1.1", "1.1.1", "1.1.2"]
    assert "9.9.9" in clauses[1]["rows"][-1][1]  # a number from elsewhere does not start a clause
    chunks = list(make_chunks("master", clauses))
    assert [c["id"] for c in chunks] == ["master:1.1.1", "master:1.1.2"]  # bare headings are dropped
    assert chunks[0]["heading"] == "Offer Document > Filing"


def test_regulations_must_count_up_by_one():
    rows = [
        (1, "Chapter I", True, 300),
        (1, "PRELIMINARY", True, 300),
        (1, "1. Short title", True, 90),
        (1, "(1) Name.", False, 108),
        (1, "7. not a heading", True, 90),
        (1, "2. Definitions", True, 90),
    ]
    assert [c["number"] for c in split_regs(rows)] == ["1", "2"]
