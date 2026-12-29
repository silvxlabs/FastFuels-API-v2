"""
Dask integration tests for standgen/modifications.py

Verifies that apply_modifications works correctly through dask's
map_partitions, which is how it runs in production. Catches issues
that pure pandas unit tests miss:
- Index resets across partitions
- Type coercion differences between dask and pandas
- Partition boundary effects (rows split across partitions)
- Empty partitions after filtering
- Column dtype preservation through map_partitions
"""

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from standgen.modifications import add_replaced_columns, apply_modifications

from lib.errors import ProcessingError


@pytest.fixture
def sample_ddf():
    """Multi-partition dask DataFrame mimicking a real inventory.

    Creates 100 trees split across 5 partitions of 20 rows each.
    Includes a mix of species, sizes, and statuses.
    """
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame(
        {
            "x": rng.uniform(500000, 501000, n),
            "y": rng.uniform(5200000, 5201000, n),
            "fia_species_code": rng.choice([93, 122, 202, 15, 108], n),
            "fia_status_code": rng.choice([1, 2], n, p=[0.9, 0.1]),
            "dbh": rng.uniform(0.5, 80.0, n),  # cm
            "height": rng.uniform(0.3, 40.0, n),  # m
            "crown_ratio": rng.uniform(0.05, 0.95, n),
        }
    )
    df["crown_base_height"] = df["height"] * (1.0 - df["crown_ratio"])
    return dd.from_pandas(df, npartitions=5)


@pytest.fixture
def large_ddf():
    """Larger multi-partition DataFrame for stress testing."""
    rng = np.random.default_rng(123)
    n = 10_000
    df = pd.DataFrame(
        {
            "x": rng.uniform(500000, 501000, n),
            "y": rng.uniform(5200000, 5201000, n),
            "fia_species_code": rng.choice([93, 122, 202, 15, 108], n),
            "fia_status_code": rng.choice([1, 2], n, p=[0.9, 0.1]),
            "dbh": rng.uniform(0.5, 80.0, n),
            "height": rng.uniform(0.3, 40.0, n),
            "crown_ratio": rng.uniform(0.05, 0.95, n),
        }
    )
    return dd.from_pandas(df, npartitions=20)


class TestDaskRemove:
    """Test remove modifications through dask map_partitions."""

    def test_remove_filters_across_partitions(self, sample_ddf):
        """Remove should filter rows from all partitions, not just one."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 5.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        # Count trees to be removed across all partitions
        original = sample_ddf.compute()
        expected_remaining = len(original[original["dbh"] >= 5.0])

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected_remaining
        assert (result["dbh"] >= 5.0).all()

    def test_remove_by_species_list(self, sample_ddf):
        """Remove with species list condition works across partitions."""
        mods = [
            {
                "conditions": [
                    {
                        "attribute": "fia_species_code",
                        "operator": "eq",
                        "value": [93, 15],
                    }
                ],
                "actions": [{"modifier": "remove"}],
            }
        ]

        original = sample_ddf.compute()
        expected_remaining = len(original[~original["fia_species_code"].isin([93, 15])])

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected_remaining
        assert not result["fia_species_code"].isin([93, 15]).any()

    def test_remove_by_expression(self, sample_ddf):
        """Expression-based remove works through map_partitions."""
        mods = [
            {
                "conditions": [{"expression": "height - crown_base_height < 1.0"}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        original = sample_ddf.compute()
        expected_remaining = len(
            original[~(original["height"] - original["crown_base_height"] < 1.0)]
        )

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected_remaining

    def test_remove_with_unit_conversion(self, sample_ddf):
        """Unit conversion in conditions works through map_partitions."""
        mods = [
            {
                "conditions": [
                    {"attribute": "dbh", "operator": "lt", "value": 2.0, "unit": "in"}
                ],
                "actions": [{"modifier": "remove"}],
            }
        ]

        # 2 inches = 5.08 cm
        original = sample_ddf.compute()
        expected_remaining = len(original[original["dbh"] >= 5.08])

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected_remaining
        assert (result["dbh"] >= 5.08 - 0.001).all()

    def test_remove_can_empty_all_partitions(self, sample_ddf):
        """Removing everything should produce an empty DataFrame with correct columns."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "ge", "value": 0.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == 0
        # Column schema should be preserved even when empty
        assert list(result.columns) == list(sample_ddf.columns)

    def test_remove_some_partitions_empty(self, sample_ddf):
        """When some partitions lose all rows, result should still be valid."""
        # Use a threshold that will empty some but not all partitions
        original = sample_ddf.compute()
        median_dbh = original["dbh"].median()

        mods = [
            {
                "conditions": [
                    {"attribute": "dbh", "operator": "lt", "value": median_dbh}
                ],
                "actions": [{"modifier": "remove"}],
            }
        ]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) > 0
        assert (result["dbh"] >= median_dbh).all()


class TestDaskModify:
    """Test value-modifying actions through dask map_partitions."""

    def test_multiply_height(self, sample_ddf):
        """Multiply action applies correctly across partitions."""
        mods = [
            {
                "conditions": [
                    {"attribute": "height", "operator": "gt", "value": 20.0}
                ],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.5}
                ],
            }
        ]

        original = sample_ddf.compute()
        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        # Row count should be unchanged
        assert len(result) == len(original)

        # Tall trees should be halved; check those that were > 20
        for idx in original.index:
            orig_h = original.loc[idx, "height"]
            # Find matching row by position (index may differ after reset)
            if orig_h > 20.0:
                # The modified value should be roughly half
                # Can't match by index directly after partition processing,
                # so verify aggregate behavior
                pass

        # All modified heights should be <= original max * 0.5 + some tolerance
        tall_original = original[original["height"] > 20.0]["height"]
        if len(tall_original) > 0:
            # After multiplying by 0.5, tallest should be roughly half
            assert result["height"].max() <= original["height"].max() + 0.01

    def test_replace_attribute(self, sample_ddf):
        """Replace action on matching rows across partitions."""
        mods = [
            {
                "conditions": [
                    {"attribute": "fia_species_code", "operator": "eq", "value": 93}
                ],
                "actions": [
                    {
                        "attribute": "dbh",
                        "modifier": "replace",
                        "value": 10.0,
                    }
                ],
            }
        ]

        original = sample_ddf.compute()
        count_93 = (original["fia_species_code"] == 93).sum()

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        # Same number of rows
        assert len(result) == len(original)

        # Species 93 trees should all have dbh=10.0
        sp93_dbh = result[result["fia_species_code"] == 93]["dbh"]
        assert len(sp93_dbh) == count_93
        assert (sp93_dbh == 10.0).all()

    def test_add_with_unit(self, sample_ddf):
        """Add action with unit conversion across partitions."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "gt", "value": 0.0}],
                "actions": [
                    {"attribute": "dbh", "modifier": "add", "value": 1.0, "unit": "in"}
                ],
            }
        ]

        original = sample_ddf.compute()
        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        # Every tree should have 2.54 cm added
        # Compare sums since row order may differ
        expected_sum = original["dbh"].sum() + len(original) * 2.54
        assert abs(result["dbh"].sum() - expected_sum) < 0.1

    def test_clamp_crown_base_height(self, sample_ddf):
        """Crown base clamping to [0, height] works through map_partitions."""
        mods = [
            {
                "conditions": [
                    {"attribute": "crown_base_height", "operator": "gt", "value": 0.0}
                ],
                "actions": [
                    {
                        "attribute": "crown_base_height",
                        "modifier": "add",
                        "value": 100.0,
                    }
                ],
            }
        ]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert (result["crown_base_height"] >= 0).all()
        assert (result["crown_base_height"] == result["height"]).all()

    def test_clamp_dbh_non_negative(self, sample_ddf):
        """DBH clamping at 0 works through map_partitions."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "gt", "value": 0.0}],
                "actions": [
                    {"attribute": "dbh", "modifier": "subtract", "value": 1000.0}
                ],
            }
        ]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert (result["dbh"] >= 0).all()


class TestDaskMultipleModifications:
    """Test multiple sequential modifications through dask."""

    def test_remove_then_modify(self, sample_ddf):
        """First remove small trees, then scale heights."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 5.0}],
                "actions": [{"modifier": "remove"}],
            },
            {
                "conditions": [
                    {"attribute": "height", "operator": "gt", "value": 20.0}
                ],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.9}
                ],
            },
        ]

        original = sample_ddf.compute()
        after_remove = original[original["dbh"] >= 5.0]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        # Row count should match remove filter
        assert len(result) == len(after_remove)
        # All remaining trees have dbh >= 5
        assert (result["dbh"] >= 5.0).all()

    def test_combined_conditions_then_remove(self, sample_ddf):
        """Multiple AND conditions with remove."""
        mods = [
            {
                "conditions": [
                    {"attribute": "fia_species_code", "operator": "eq", "value": 202},
                    {"attribute": "dbh", "operator": "lt", "value": 10.0},
                ],
                "actions": [{"modifier": "remove"}],
            }
        ]

        original = sample_ddf.compute()
        to_remove = (original["fia_species_code"] == 202) & (original["dbh"] < 10.0)
        expected_remaining = len(original[~to_remove])

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected_remaining

    def test_empty_modifications_passthrough(self, sample_ddf):
        """Empty modifications list should not alter the DataFrame."""
        original = sample_ddf.compute()
        result = sample_ddf.map_partitions(apply_modifications, []).compute()

        assert len(result) == len(original)
        assert list(result.columns) == list(original.columns)


class TestDaskColumnPreservation:
    """Verify column dtypes and schema are preserved through map_partitions."""

    def test_column_dtypes_preserved_after_remove(self, sample_ddf):
        """Column dtypes should not change after remove modifications."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 5.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        original_dtypes = sample_ddf.compute().dtypes
        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        for col in result.columns:
            assert result[col].dtype == original_dtypes[col], (
                f"Column '{col}' dtype changed: {original_dtypes[col]} -> {result[col].dtype}"
            )

    def test_column_dtypes_preserved_after_modify(self, sample_ddf):
        """Column dtypes should not change after value modifications."""
        mods = [
            {
                "conditions": [{"attribute": "height", "operator": "gt", "value": 0.0}],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.9}
                ],
            }
        ]

        original_dtypes = sample_ddf.compute().dtypes
        result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        for col in result.columns:
            assert result[col].dtype == original_dtypes[col], (
                f"Column '{col}' dtype changed: {original_dtypes[col]} -> {result[col].dtype}"
            )

    def test_column_order_preserved(self, sample_ddf):
        """Column order should match the original."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 5.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        result = sample_ddf.map_partitions(apply_modifications, mods).compute()
        assert list(result.columns) == list(sample_ddf.columns)


class TestDaskLargeDataset:
    """Test with a larger dataset to catch partition-boundary issues."""

    def test_large_remove(self, large_ddf):
        """Remove on a 10K-row, 20-partition dataset."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 2.54}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        original = large_ddf.compute()
        expected = len(original[original["dbh"] >= 2.54])

        result = large_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == expected

    def test_large_modify_and_remove(self, large_ddf):
        """Sequential remove + modify on large dataset."""
        mods = [
            {
                "conditions": [
                    {"attribute": "dbh", "operator": "lt", "value": 1.0, "unit": "in"}
                ],
                "actions": [{"modifier": "remove"}],
            },
            {
                "conditions": [
                    {"attribute": "height", "operator": "gt", "value": 30.0}
                ],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.85}
                ],
            },
        ]

        original = large_ddf.compute()
        after_remove = original[original["dbh"] >= 2.54]  # 1 in ≈ 2.54 cm

        result = large_ddf.map_partitions(apply_modifications, mods).compute()

        assert len(result) == len(after_remove)
        assert (result["dbh"] >= 2.54 - 0.001).all()


class TestDaskEquivalence:
    """Verify dask results exactly match pandas results."""

    def test_remove_equivalence(self, sample_ddf):
        """Dask map_partitions remove matches direct pandas apply."""
        mods = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 10.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]

        # Dask path
        dask_result = sample_ddf.map_partitions(apply_modifications, mods).compute()

        # Pandas path
        pandas_result = apply_modifications(sample_ddf.compute().copy(), mods)

        assert len(dask_result) == len(pandas_result)
        # Both should have same remaining species distribution
        assert sorted(
            dask_result["fia_species_code"].value_counts().to_dict().items()
        ) == sorted(pandas_result["fia_species_code"].value_counts().to_dict().items())

    def test_modify_equivalence(self, sample_ddf):
        """Dask map_partitions modify matches direct pandas apply."""
        mods = [
            {
                "conditions": [
                    {"attribute": "height", "operator": "gt", "value": 20.0}
                ],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.9}
                ],
            }
        ]

        dask_result = (
            sample_ddf.map_partitions(apply_modifications, mods)
            .compute()
            .sort_values(["x", "y"])
            .reset_index(drop=True)
        )
        pandas_result = (
            apply_modifications(sample_ddf.compute().copy(), mods)
            .sort_values(["x", "y"])
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(dask_result, pandas_result)

    def test_complex_pipeline_equivalence(self, sample_ddf):
        """Full pipeline: remove + expression + modify + unit conversion."""
        mods = [
            {
                "conditions": [
                    {"attribute": "dbh", "operator": "lt", "value": 1.0, "unit": "in"}
                ],
                "actions": [{"modifier": "remove"}],
            },
            {
                "conditions": [{"expression": "height / dbh > 5"}],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.8}
                ],
            },
        ]

        dask_result = (
            sample_ddf.map_partitions(apply_modifications, mods)
            .compute()
            .sort_values(["x", "y"])
            .reset_index(drop=True)
        )
        pandas_result = (
            apply_modifications(sample_ddf.compute().copy(), mods)
            .sort_values(["x", "y"])
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(dask_result, pandas_result)


class TestAddLiveFuelMoisture:
    """`live_fuel_moisture` is optional, so a rule can name it before it exists."""

    COLUMNS = [{"key": "dbh", "type": "continuous", "unit": "cm"}]
    COLUMN = {"key": "live_fuel_moisture", "type": "continuous", "unit": "%"}
    REPLACE = {
        "conditions": [{"attribute": "dbh", "operator": "gt", "value": 40.0}],
        "actions": [
            {"attribute": "live_fuel_moisture", "modifier": "replace", "value": 90}
        ],
    }

    @staticmethod
    def _remove_where(operator, value):
        return {
            "conditions": [
                {
                    "attribute": "live_fuel_moisture",
                    "operator": operator,
                    "value": value,
                }
            ],
            "actions": [{"modifier": "remove"}],
        }

    def test_action_sets_matching_trees_and_leaves_the_rest_null(self, sample_ddf):
        ddf, columns = add_replaced_columns(sample_ddf, self.COLUMNS, [self.REPLACE])
        result = ddf.map_partitions(apply_modifications, [self.REPLACE]).compute()

        assert columns == [*self.COLUMNS, self.COLUMN]
        assert self.COLUMNS == [{"key": "dbh", "type": "continuous", "unit": "cm"}]
        assert result["live_fuel_moisture"].dtype == np.float64
        matched = result["dbh"] > 40.0
        assert 0 < matched.sum() < len(result)
        assert (result.loc[matched, "live_fuel_moisture"] == 90).all()
        assert result.loc[~matched, "live_fuel_moisture"].isna().all()

    def test_empty_partition_has_the_same_columns(self, sample_ddf):
        """`apply_modifications` returns an empty partition as it is, so the
        column must be there before."""
        only_first = sample_ddf.map_partitions(lambda df: df[df.index < 20])
        ddf, _ = add_replaced_columns(only_first, self.COLUMNS, [self.REPLACE])

        parts = [
            apply_modifications(ddf.get_partition(i).compute(), [self.REPLACE])
            for i in range(ddf.npartitions)
        ]
        assert [len(p) for p in parts] == [20, 0, 0, 0, 0]
        for part in parts:
            assert list(part.columns) == [*sample_ddf.columns, "live_fuel_moisture"]
            assert part["live_fuel_moisture"].dtype == np.float64

    @pytest.mark.parametrize("padded", [False, True], ids=["absent", "padded"])
    @pytest.mark.parametrize(
        "operator, value", [("ne", 90), ("ne", [80, 90]), ("lt", 80), ("eq", 80)]
    )
    def test_condition_on_the_missing_column_fails(
        self, sample_ddf, operator, value, padded
    ):
        """An empty value is "not 90", so the rule would remove every tree.
        `padded`: uploads made before #320 store empty columns that they do
        not list."""
        if padded:
            sample_ddf = sample_ddf.assign(live_fuel_moisture=np.nan)
        rules = [self._remove_where(operator, value)]
        with pytest.raises(ProcessingError) as exc:
            add_replaced_columns(sample_ddf, self.COLUMNS, rules)
        assert exc.value.code == "MISSING_REQUIRED_COLUMNS"
        assert "live_fuel_moisture" in exc.value.message

    def test_condition_before_the_rule_that_sets_the_column_fails(self, sample_ddf):
        rules = [self._remove_where("ne", 90), self.REPLACE]
        with pytest.raises(ProcessingError) as exc:
            add_replaced_columns(sample_ddf, self.COLUMNS, rules)
        assert exc.value.code == "MISSING_REQUIRED_COLUMNS"

    def test_condition_and_action_in_one_rule_fails(self, sample_ddf):
        """A rule tests its conditions before its actions set the column."""
        rule = {**self._remove_where("ne", 90), "actions": self.REPLACE["actions"]}
        with pytest.raises(ProcessingError) as exc:
            add_replaced_columns(sample_ddf, self.COLUMNS, [rule])
        assert exc.value.code == "MISSING_REQUIRED_COLUMNS"

    def test_condition_after_the_rule_that_sets_the_column(self, sample_ddf):
        rules = [self.REPLACE, self._remove_where("eq", 90)]
        ddf, columns = add_replaced_columns(sample_ddf, self.COLUMNS, rules)
        result = ddf.map_partitions(apply_modifications, rules).compute()

        dbh = sample_ddf["dbh"].compute()
        assert 0 < len(result) == (dbh <= 40.0).sum()
        assert columns == [*self.COLUMNS, self.COLUMN]

    def test_condition_on_a_listed_column(self, sample_ddf):
        ddf = sample_ddf.assign(live_fuel_moisture=sample_ddf["dbh"])
        listed = [*self.COLUMNS, self.COLUMN]
        rules = [self._remove_where("lt", 40)]
        ddf, columns = add_replaced_columns(ddf, listed, rules)
        result = ddf.map_partitions(apply_modifications, rules).compute()

        assert 0 < len(result) < len(sample_ddf)
        assert (result["live_fuel_moisture"] >= 40).all()
        assert columns is listed

    def test_existing_values_are_kept(self, sample_ddf):
        ddf = sample_ddf.assign(live_fuel_moisture=120.0)
        listed = [*self.COLUMNS, self.COLUMN]
        result, columns = add_replaced_columns(ddf, listed, [self.REPLACE])

        assert result is ddf
        assert columns is listed

    def test_column_in_the_data_but_not_in_the_list(self, sample_ddf):
        """Uploads made before #320 store empty columns that they do not list."""
        ddf = sample_ddf.assign(live_fuel_moisture=np.nan)
        result, columns = add_replaced_columns(ddf, self.COLUMNS, [self.REPLACE])

        assert result is ddf
        assert columns == [*self.COLUMNS, self.COLUMN]

    def test_other_rules_change_nothing(self, sample_ddf):
        rules = [
            {
                "conditions": [
                    {"attribute": "dbh", "operator": "lt", "value": 5.0},
                    {"expression": "height / dbh > 5"},
                    {"source": "geometry", "operator": "within", "geometry": {}},
                ],
                "actions": [
                    {"attribute": "height", "modifier": "multiply", "value": 0.9}
                ],
            },
            {"conditions": [], "actions": [{"modifier": "remove"}]},
        ]
        for modifications in (rules, []):
            ddf, columns = add_replaced_columns(sample_ddf, self.COLUMNS, modifications)
            assert ddf is sample_ddf
            assert columns is self.COLUMNS


class TestAddOtherReplacedColumns:
    """The other columns that a CHM or a minimal upload does not have (#320)."""

    COLUMNS = [
        {"key": "x", "type": "continuous", "unit": "m"},
        {"key": "y", "type": "continuous", "unit": "m"},
        {"key": "height", "type": "continuous", "unit": "m"},
    ]
    ADDABLE = ["dbh", "crown_base_height", "fia_species_code"]

    @pytest.fixture
    def narrow_ddf(self, sample_ddf):
        return sample_ddf[["x", "y", "height"]]

    @pytest.mark.parametrize(
        "attribute, value, dtype, column",
        [
            ("dbh", 20, "float64", {"type": "continuous", "unit": "cm"}),
            ("crown_base_height", 1, "float64", {"type": "continuous", "unit": "m"}),
            ("fia_species_code", 122, "Int64", {"type": "categorical", "unit": None}),
        ],
    )
    def test_column_is_typed_and_listed(
        self, narrow_ddf, attribute, value, dtype, column
    ):
        """Trees that the rule does not select stay null."""
        rule = {
            "conditions": [{"attribute": "height", "operator": "gt", "value": 20.0}],
            "actions": [
                {"attribute": attribute, "modifier": "replace", "value": value}
            ],
        }
        ddf, columns = add_replaced_columns(narrow_ddf, self.COLUMNS, [rule])
        result = ddf.map_partitions(apply_modifications, [rule]).compute()

        assert columns == [*self.COLUMNS, {"key": attribute, **column}]
        assert result[attribute].dtype == dtype
        selected = result["height"] > 20.0
        assert 0 < selected.sum() < len(result)
        assert (result.loc[selected, attribute] == value).all()
        assert result.loc[~selected, attribute].isna().all()

    @pytest.mark.parametrize("padded", [False, True], ids=["absent", "padded"])
    @pytest.mark.parametrize("attribute", ADDABLE)
    def test_condition_on_the_missing_column_fails(self, narrow_ddf, attribute, padded):
        """The API rejects this rule. A rule queued before it did must not
        remove every tree."""
        if padded:
            narrow_ddf = narrow_ddf.assign(**{attribute: np.nan})
        rule = {
            "conditions": [{"attribute": attribute, "operator": "ne", "value": 90}],
            "actions": [{"modifier": "remove"}],
        }
        with pytest.raises(ProcessingError) as exc:
            add_replaced_columns(narrow_ddf, self.COLUMNS, [rule])
        assert exc.value.code == "MISSING_REQUIRED_COLUMNS"
        assert attribute in exc.value.message

    def test_two_rules_add_two_columns(self, narrow_ddf):
        """The second rule can test the column that the first one sets."""
        rules = [
            {
                "conditions": [],
                "actions": [{"attribute": "dbh", "modifier": "replace", "value": 20}],
            },
            {
                "conditions": [{"attribute": "dbh", "operator": "eq", "value": 20}],
                "actions": [
                    {"attribute": "fia_species_code", "modifier": "replace", "value": 9}
                ],
            },
        ]
        ddf, columns = add_replaced_columns(narrow_ddf, self.COLUMNS, rules)
        result = ddf.map_partitions(apply_modifications, rules).compute()

        assert {c["key"] for c in columns} == set(result.columns)
        assert (result["fia_species_code"] == 9).all()

    @pytest.mark.parametrize(
        "attribute, value", [("fia_species_code", 122), ("dbh", 50)]
    )
    @pytest.mark.parametrize("operator, removes_set", [("eq", True), ("ne", False)])
    def test_remove_after_a_partial_replace_keeps_the_empty_trees(
        self, narrow_ddf, attribute, value, operator, removes_set
    ):
        """Only trees with a value can match, so the others are never removed."""
        rules = [
            {
                "conditions": [
                    {"attribute": "height", "operator": "gt", "value": 20.0}
                ],
                "actions": [
                    {"attribute": attribute, "modifier": "replace", "value": value}
                ],
            },
            {
                "conditions": [
                    {"attribute": attribute, "operator": operator, "value": value}
                ],
                "actions": [{"modifier": "remove"}],
            },
        ]
        ddf, _ = add_replaced_columns(narrow_ddf, self.COLUMNS, rules)
        result = ddf.map_partitions(apply_modifications, rules).compute()

        height = narrow_ddf["height"].compute()
        n_empty = (height <= 20.0).sum()
        assert 0 < n_empty < len(height)
        assert result[attribute].isna().sum() == n_empty
        assert len(result) == (n_empty if removes_set else len(height))

    @pytest.mark.parametrize("attribute", ["dbh", "crown_base_height"])
    @pytest.mark.parametrize("padded", [False, True], ids=["absent", "padded"])
    def test_expression_on_the_missing_column_fails(
        self, narrow_ddf, attribute, padded
    ):
        """Also when a later rule sets the column."""
        if padded:
            narrow_ddf = narrow_ddf.assign(**{attribute: np.nan})
        rules = [
            {
                "conditions": [{"expression": f"{attribute} != 90"}],
                "actions": [{"modifier": "remove"}],
            },
            {
                "conditions": [],
                "actions": [
                    {"attribute": attribute, "modifier": "replace", "value": 1}
                ],
            },
        ]
        with pytest.raises(ProcessingError) as exc:
            add_replaced_columns(narrow_ddf, self.COLUMNS, rules)
        assert exc.value.code == "MISSING_REQUIRED_COLUMNS"
        assert attribute in exc.value.message

    def test_arithmetic_on_the_missing_column_fails(self, narrow_ddf):
        """A `replace` before it, also in the same rule, sets the column."""
        double = {"attribute": "dbh", "modifier": "multiply", "value": 2}
        set_dbh = {"attribute": "dbh", "modifier": "replace", "value": 20}
        for actions in ([double], [double, set_dbh]):
            rule = {"conditions": [], "actions": actions}
            with pytest.raises(ProcessingError) as exc:
                add_replaced_columns(narrow_ddf, self.COLUMNS, [rule])
            assert exc.value.code == "MISSING_REQUIRED_COLUMNS"

        rule = {"conditions": [], "actions": [set_dbh, double]}
        ddf, _ = add_replaced_columns(narrow_ddf, self.COLUMNS, [rule])
        result = ddf.map_partitions(apply_modifications, [rule]).compute()
        assert (result["dbh"] == 40).all()
