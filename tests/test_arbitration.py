"""多文档仲裁：一致 / 权威 / 版本 / 钉住 / 无法裁决。"""

from docfa.arbitration import Claim, arbitrate, detect


def test_equivalent_numbers_are_not_a_conflict():
    claims = [
        Claim("s1", "研发费用", "2023", "1,284,530"),
        Claim("s2", "研发费用", "2023", "1284530"),
    ]
    assert detect(claims) == []


def test_trust_wins():
    claims = [
        Claim("s1", "研发费用", "2023", "1,284,530", trust=0.9),
        Claim("s2", "研发费用", "2023", "1,500,000", trust=0.4),
    ]
    res = arbitrate(claims)[0][1]
    assert res.kind == "resolved"
    assert res.chosen.slot_id == "s1"


def test_version_resolves_when_trust_equal():
    claims = [
        Claim("s1", "研发费用", "2023", "1,284,530", version=1),
        Claim("s2", "研发费用", "2023", "1,500,000", version=2),
    ]
    res = arbitrate(claims)[0][1]
    assert res.kind == "resolved"
    assert res.chosen.slot_id == "s2"


def test_pin_resolves_when_trust_and_version_equal():
    claims = [Claim("s1", "政策", "有效期", "三年", pinned=True), Claim("s2", "政策", "有效期", "两年")]
    res = arbitrate(claims)[0][1]
    assert res.chosen.slot_id == "s1"


def test_unresolved_conflict_presents_both():
    claims = [
        Claim("s1", "毛利率", "2023", "32%", retrieval=0.5),
        Claim("s2", "毛利率", "2023", "35%", retrieval=0.5),
    ]
    res = arbitrate(claims)[0][1]
    assert res.kind == "unresolved"
    assert res.chosen is None
    assert len(res.presented) == 2
