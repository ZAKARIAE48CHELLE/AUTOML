import pytest
from scipy import stats

from app import stat_tests as st

SCHEMA = [{"name": "tenure", "dtype": "int"}, {"name": "contract", "dtype": "category"},
          {"name": "churn", "dtype": "category"}, {"name": "charges", "dtype": "float"}]
ROWS = [{"tenure": t, "contract": c, "churn": ch, "charges": t * 2.5 + (i % 3)}
        for i, (t, c, ch) in enumerate([(1, "m", "y"), (3, "m", "y"), (2, "m", "n"), (5, "m", "y"), (12, "a", "n"),
                                        (15, "a", "n"), (11, "a", "y"), (30, "b", "n"), (28, "b", "n"), (35, "b", "n")])]


def test_resolve_by_id_name_and_alias():
    assert st.resolve("anova") == "anova"
    assert st.resolve("my_test", "ANOVA à un facteur") == "anova"
    assert st.resolve("khi_deux") == "chi2"
    assert st.resolve("unknown_thing") is None


def test_anova_matches_scipy():
    r = st.run("anova", ROWS, SCHEMA, value="tenure", group="contract")
    g = {"m": [1, 3, 2, 5], "a": [12, 15, 11], "b": [30, 28, 35]}
    exp = stats.f_oneway(*g.values())
    assert r["statistic"] == pytest.approx(exp.statistic, rel=1e-6)
    assert r["reject_h0"] is True and r["details"]["df_between"] == 2 and r["n"] == 10


def test_chi2_and_pearson():
    assert st.run("chi2", ROWS, SCHEMA, x="contract", y="churn")["details"]["df"] == 2
    r = st.run("pearson", ROWS, SCHEMA, x="tenure", y="charges")
    assert r["statistic"] > 0.99


def test_errors():
    with pytest.raises(st.StatTestError) as e:
        st.run("anova", ROWS, SCHEMA, value="contract", group="churn")
    assert e.value.code == "STAT_DTYPE_MISMATCH"
    with pytest.raises(st.StatTestError) as e:
        st.run("ttest", ROWS, SCHEMA, value="tenure", group="contract")
    assert e.value.code == "STAT_GROUPS"


def test_roles_mixed_up_by_the_caller_are_fixed():
    r = st.run("anova", ROWS, SCHEMA, group="contract", x="tenure")
    assert r["columns"] == {"value": "tenure", "group": "contract"}
    assert st.run("chi2", ROWS, SCHEMA, value="contract", group="churn")["columns"] == {"x": "contract", "y": "churn"}
