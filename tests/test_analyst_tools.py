import pandas as pd
import pytest

from analyst_tools import (
    describe_columns,
    filter_rows,
    groupby_aggregate,
    load_csv,
    _datasets,
    _current,
)

CSV = (
    "region,product,units,revenue\n"
    "EMEA,Widget,10,500\n"
    "EMEA,Gadget,20,1200\n"
    "APAC,Widget,15,750\n"
    "APAC,Gadget,5,250\n"
    "AMER,Widget,8,400\n"
    "AMER,Gadget,30,1800\n"
    "AMER,,3,150\n"
)


@pytest.fixture(autouse=True)
def _fresh_store():
    _datasets.clear()
    _current.clear()
    yield
    _datasets.clear()
    _current.clear()


@pytest.mark.asyncio
async def test_load_csv_returns_shape():
    result = await load_csv(filename="sales.csv", csv_content=CSV)
    assert result["rows"] == 7
    assert result["columns"] == ["region", "product", "units", "revenue"]
    assert result["filename"] == "sales.csv"


@pytest.mark.asyncio
async def test_load_csv_rejects_garbage():
    from mistralai import agents

    with pytest.raises(agents.ToolError):
        await load_csv(filename="bad.csv", csv_content="this is not,a csv\n\"unclosed")


@pytest.mark.asyncio
async def test_describe_columns():
    await load_csv(filename="sales.csv", csv_content=CSV)
    result = await describe_columns(filename="sales.csv")
    by_name = {c["name"]: c for c in result["columns"]}
    assert result["rows"] == 7
    assert by_name["revenue"]["min"] == 150
    assert by_name["revenue"]["max"] == 1800
    assert by_name["region"]["unique"] == 3
    assert by_name["product"]["non_null"] == 6


@pytest.mark.asyncio
async def test_filter_rows_equality_and_null():
    await load_csv(filename="sales.csv", csv_content=CSV)
    result = await filter_rows(
        conditions=[{"column": "region", "op": "eq", "value": "EMEA"}],
        filename="sales.csv",
    )
    assert result["matching_rows"] == 2
    assert result["total_rows"] == 7

    nulls = await filter_rows(
        conditions=[{"column": "product", "op": "isnull"}], filename="sales.csv"
    )
    assert nulls["matching_rows"] == 1


@pytest.mark.asyncio
async def test_filter_rows_numeric_compare_and_in():
    await load_csv(filename="sales.csv", csv_content=CSV)
    result = await filter_rows(
        conditions=[{"column": "revenue", "op": "gt", "value": 700}],
        filename="sales.csv",
    )
    assert result["matching_rows"] == 3

    result = await filter_rows(
        conditions=[{"column": "region", "op": "in", "value": ["APAC", "AMER"]}],
        filename="sales.csv",
    )
    assert result["matching_rows"] == 5


@pytest.mark.asyncio
async def test_filter_rows_unknown_column_is_tool_error():
    from mistralai import agents

    await load_csv(filename="sales.csv", csv_content=CSV)
    with pytest.raises(agents.ToolError):
        await filter_rows(
            conditions=[{"column": "nope", "op": "eq", "value": 1}],
            filename="sales.csv",
        )


@pytest.mark.asyncio
async def test_groupby_aggregate_sums_per_region():
    await load_csv(filename="sales.csv", csv_content=CSV)
    result = await groupby_aggregate(
        group_by=["region"],
        aggregations=[{"column": "revenue", "op": "sum"}],
        filename="sales.csv",
        order_by="sum_revenue",
    )
    assert result["total_groups"] == 3
    assert result["groups"][0] == {"region": "AMER", "sum_revenue": 2350.0}
    by_region = {g["region"]: g["sum_revenue"] for g in result["groups"]}
    assert by_region["EMEA"] == 1700.0
    assert by_region["APAC"] == 1000.0


@pytest.mark.asyncio
async def test_groupby_aggregate_with_conditions_and_count():
    await load_csv(filename="sales.csv", csv_content=CSV)
    result = await groupby_aggregate(
        group_by=["region"],
        aggregations=[{"op": "count"}, {"column": "revenue", "op": "mean"}],
        filename="sales.csv",
        conditions=[{"column": "product", "op": "eq", "value": "Widget"}],
    )
    by_region = {g["region"]: g for g in result["groups"]}
    assert by_region["EMEA"]["count"] == 1
    assert by_region["APAC"]["mean_revenue"] == 750.0
    assert "AMER" in by_region


@pytest.mark.asyncio
async def test_groupby_aggregate_truncates_many_groups():
    long_csv = "k,v\n" + "".join(f"g{i},{i}\n" for i in range(80))
    await load_csv(filename="long.csv", csv_content=long_csv)
    result = await groupby_aggregate(
        group_by=["k"],
        aggregations=[{"column": "v", "op": "sum"}],
        filename="long.csv",
    )
    assert result["total_groups"] == 80
    assert len(result["groups"]) == 50
    assert result["truncated"] is True


@pytest.mark.asyncio
async def test_no_file_loaded_is_tool_error():
    from mistralai import agents

    with pytest.raises(agents.ToolError):
        await describe_columns(filename="")
