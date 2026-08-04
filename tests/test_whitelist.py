import pytest
from tvt.whitelist import HORIZONTAL_FEATURES, LEAKAGE_COLUMNS, assert_no_leakage

def test_whitelist_exact():
    assert HORIZONTAL_FEATURES == ["MD","X","Y","Z","GR","TVT_input"]

def test_guard_passes_on_clean_columns():
    assert_no_leakage(["MD","X","Y","Z","GR","TVT_input"])  # no raise

def test_guard_raises_on_top():
    with pytest.raises(ValueError, match="ANCC"):
        assert_no_leakage(["MD","X","ANCC"])

def test_guard_raises_on_same_well_tvt():
    with pytest.raises(ValueError, match="TVT"):
        assert_no_leakage(["MD","GR","TVT"])
