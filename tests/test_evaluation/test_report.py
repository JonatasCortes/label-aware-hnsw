from src.core.stats import SearchStats
from src.core.types import ClassGroup, GroupRecall, RecallReport
from src.evaluation.benchmark import AlgorithmResult, CurvePoint
from src.evaluation.comparison import EqualCostRow
from src.evaluation.report import format_build_costs, format_curve, format_equal_cost


def point(candidates: int = 10, cost: float = 100.0, visited: float = 50.0, hops: float = 5.0, overall: float = 0.9, groups: dict[ClassGroup, GroupRecall] | None = None) -> CurvePoint:
    return CurvePoint(candidates, RecallReport(overall, groups or {}), cost, visited, hops)


def result_of(name: str, distances: int = 1000, seconds: float = 1.0, curve: tuple[CurvePoint, ...] = ()) -> AlgorithmResult:
    return AlgorithmResult(name, SearchStats(distance_computations=distances), seconds, curve)


def table_rows(text: str) -> list[list[str]]:
    return [[cell.strip() for cell in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("|")]


def test_curve_table_starts_with_the_algorithm_name_in_bold() -> None:
    text = format_curve(result_of("label-aware", curve=(point(),)))
    assert text.splitlines()[0] == "**label-aware**"


def test_curve_table_has_the_expected_columns_in_order() -> None:
    header = table_rows(format_curve(result_of("a", curve=(point(),))))[0]
    assert header == ["candidates", "distances/query", "nodes visited", "hops",
                      "overall", *[group.value for group in ClassGroup]]


def test_curve_table_has_a_separator_line_with_one_cell_per_column() -> None:
    rows = table_rows(format_curve(result_of("a", curve=(point(),))))
    assert rows[1] == ["---"] * len(rows[0])


def test_curve_table_has_one_row_per_point_in_the_order_of_the_curve() -> None:
    curve = (point(candidates=40), point(candidates=10), point(candidates=20))
    rows = table_rows(format_curve(result_of("a", curve=curve)))[2:]
    assert [row[0] for row in rows] == ["40", "10", "20"]


def test_every_curve_row_has_as_many_cells_as_the_header() -> None:
    groups = {ClassGroup.FEW: GroupRecall(0.5, 3)}
    curve = (point(groups=groups), point(), point(groups=groups))
    rows = table_rows(format_curve(result_of("a", curve=curve)))
    assert {len(row) for row in rows} == {len(rows[0])}


def test_curve_numbers_are_rounded_for_reading() -> None:
    values = point(candidates=40, cost=123.456,
                   visited=99.04, hops=7.26, overall=0.91234)
    row = table_rows(format_curve(result_of("a", curve=(values,))))[2]
    assert row[:5] == ["40", "123.5", "99.0", "7.3", "0.912"]


def test_group_cells_show_recall_and_number_of_queries_or_a_dash_when_missing() -> None:
    groups = {ClassGroup.FEW: GroupRecall(
        0.5, 40), ClassGroup.MANY: GroupRecall(0.912, 7)}
    row = table_rows(format_curve(
        result_of("a", curve=(point(groups=groups),))))[2]
    cells = dict(zip([group.value for group in ClassGroup], row[5:]))
    assert cells[ClassGroup.FEW.value] == "0.500 (n=40)"
    assert cells[ClassGroup.MEDIUM.value] == "-"
    assert cells[ClassGroup.MANY.value] == "0.912 (n=7)"


def test_unlabeled_results_show_a_dash_in_every_group_column() -> None:
    row = table_rows(format_curve(result_of("a", curve=(point(),))))[2]
    assert row[5:] == ["-"] * len(ClassGroup)


def test_curve_without_points_gives_only_the_header_and_the_separator() -> None:
    assert len(table_rows(format_curve(result_of("a")))) == 2


def test_equal_cost_table_uses_the_algorithm_names_as_column_titles() -> None:
    header = table_rows(format_equal_cost([], "hnsw", "label-aware"))[0]
    assert header == ["recall of", "distances/query",
                      "hnsw", "label-aware", "gain (pp)"]


def test_equal_cost_rows_show_selection_cost_recalls_and_the_signed_gain() -> None:
    rows = [EqualCostRow(150.0, None, 0.5, 0.53),
            EqualCostRow(100.0, ClassGroup.FEW, 0.5, 0.485),
            EqualCostRow(200.0, ClassGroup.MANY, 0.8, 0.8)]
    table = table_rows(format_equal_cost(rows, "hnsw", "new"))[2:]
    assert table == [["overall", "150.0", "0.500", "0.530", "+3.0"],
                     [ClassGroup.FEW.value, "100.0", "0.500", "0.485", "-1.5"],
                     [ClassGroup.MANY.value, "200.0", "0.800", "0.800", "+0.0"]]


def test_equal_cost_table_without_rows_gives_only_the_header_and_the_separator() -> None:
    assert len(table_rows(format_equal_cost([], "a", "b"))) == 2


def test_build_cost_table_has_one_row_per_algorithm_in_the_given_order() -> None:
    results = [result_of("hnsw"), result_of("label-aware", distances=1200)]
    rows = table_rows(format_build_costs(results))
    assert rows[0] == ["algorithm", "build distances",
                       "vs first", "build seconds"]
    assert [row[0] for row in rows[2:]] == ["hnsw", "label-aware"]


def test_build_cost_is_compared_with_the_first_algorithm() -> None:
    results = [result_of("hnsw", distances=1000, seconds=1.234),
               result_of("more", distances=1200),
               result_of("less", distances=900)]
    rows = table_rows(format_build_costs(results))[2:]
    assert [row[1:3] for row in rows] == [
        ["1000", "+0.0%"], ["1200", "+20.0%"], ["900", "-10.0%"]]
    assert rows[0][3] == "1.23"


def test_build_cost_table_without_results_gives_only_the_header_and_the_separator() -> None:
    assert len(table_rows(format_build_costs([]))) == 2


def test_build_cost_compared_with_a_reference_that_spent_nothing_is_not_available() -> None:
    results = [result_of("empty", distances=0),
               result_of("other", distances=50)]
    rows = table_rows(format_build_costs(results))[2:]
    assert rows[1][2] == "n/a"
