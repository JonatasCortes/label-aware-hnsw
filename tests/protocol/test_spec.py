"""The specification types expand grids, pair runs and identify them as the plan requires."""

import pickle
import subprocess
import sys

import pytest

from src.protocol import FULL, BuildSpec, Condition, Experiment, Measurement, Streams
from src.protocol.constants import PREFIX_EF_GRID

INATURALIST = Condition("inaturalist")


def small_experiment(**changes: object) -> Experiment:
    fields: dict[str, object] = {"name": "small", "question": "q", "hypotheses": ("E1",), "priority": 1,
                                 "conditions": (INATURALIST,), "replicates": {0.0: 3, 1.0: 2}, **changes}
    return Experiment(**fields)  # type: ignore[arg-type]


def test_expansion_covers_the_grid_and_pairs_replicates() -> None:
    experiment = small_experiment(orders=("random", "rare_last"), max_neighbors=(8, 16), pilot=(1.0,))
    builds = experiment.builds()
    assert len(builds) == 2 * 2 * (3 + 2)
    assert {build.replicate for build in builds if build.alpha == 1.0} == {0, 1}
    assert experiment.simulations() == ()
    assert [(b.alpha, b.replicate, b.order, b.max_neighbors) for b in experiment.pilot_builds()] == [(1.0, 0, "random", 8)]
    simulation = small_experiment(kind="simulation", measurements=())
    assert len(simulation.simulations()) == 5 and simulation.builds() == ()


def test_replicate_ranges_name_new_replicates_and_keep_counts_as_prefixes() -> None:
    fresh = small_experiment(replicates={0.0: range(10, 13), 1.0: range(10, 12)}, pilot=(1.0,))
    assert sorted({build.replicate for build in fresh.builds()}) == [10, 11, 12]
    assert fresh.pilot_builds()[0].replicate == 10
    counted = {build.key for build in small_experiment().builds()}
    explicit = {build.key for build in small_experiment(replicates={0.0: range(3), 1.0: range(2)}).builds()}
    assert counted == explicit  # a count and the range it stands for are the same runs
    old = {build.key: build.streams for build in small_experiment().builds()}
    extended = {build.key: build.streams for build in small_experiment(replicates={0.0: 10, 1.0: 10}).builds()}
    assert old.items() <= extended.items()  # extending a count keeps every earlier run and its streams


def test_builds_differing_only_in_measurements_share_the_index() -> None:
    full = small_experiment().builds()
    prefix = small_experiment(measurements=(Measurement(0.1, PREFIX_EF_GRID, controls=False),)).builds()
    assert [build.build_key for build in full] == [build.build_key for build in prefix]
    assert all(a.key != b.key for a, b in zip(full, prefix))


def test_streams_pair_alpha_m_and_order_but_not_replicates_or_conditions() -> None:
    def streams(**changes: object) -> Streams:
        fields: dict[str, object] = {"condition": INATURALIST, "replicate": 2, "alpha": 0.0,
                                     "max_neighbors": 16, "order": "random", **changes}
        return BuildSpec(**fields).streams  # type: ignore[arg-type]

    base = streams()
    assert streams(alpha=1.0) == base
    assert streams(max_neighbors=8) == base
    assert streams(order="rare_last") == base
    assert len({base.data, base.order, base.policy}) == 3
    other_replicate = streams(replicate=3)
    other_condition = streams(condition=Condition("inaturalist", "stratified_classes", {"count": 100}))
    for other in (other_replicate, other_condition):
        assert {other.data, other.order, other.policy}.isdisjoint({base.data, base.order, base.policy})


def test_streams_never_change() -> None:
    """Changing the derivation would silently change every replicate; this pins it."""
    streams = Streams.derive(INATURALIST, 0)
    assert streams == Streams.derive(Condition("inaturalist", "all"), 0)
    assert (streams.data, streams.order, streams.policy) == PINNED_STREAMS


PINNED_STREAMS = (4671434806267590865, 17816755462052499165, 17975175569087643882)


def test_parameters_are_normalised() -> None:
    first = Condition("cifar100", "matched_long_tail", {"total": 10_899.0, "ratio": 10})
    second = Condition("cifar100", "matched_long_tail", {"ratio": 10.0, "total": 10_899})
    assert first == second and first.key == second.key
    assert first.transform_params == {"ratio": 10, "total": 10_899}
    assert isinstance(first.transform_params["total"], int)
    assert first.label == "cifar100/matched_long_tail(ratio=10,total=10899)"
    with pytest.raises(TypeError):
        first.transform_params["ratio"] = 5  # type: ignore[index]


def test_keys_name_the_kind_of_run() -> None:
    build = small_experiment().builds()[0]
    assert '"run":"build"' in build.key and "measurements" in build.key
    assert "measurements" not in build.build_key
    simulation = small_experiment(kind="simulation", measurements=()).simulations()[0]
    assert '"run":"simulation"' in simulation.key


@pytest.mark.parametrize("changes", [
    {"hypotheses": ("X9",)},
    {"replicates": {1.5: 3}},
    {"replicates": {0.0: 0}},
    {"replicates": {0.0: range(5, 5)}},
    {"replicates": {0.0: range(0, 10, 2)}},
    {"name": "Bad-Name"},
    {"measurements": ()},
    {"kind": "simulation"},
    {"pilot": (0.5,)},
    {"max_neighbors": (1,)},
    {"measurements": (FULL, Measurement(0.5))},
])
def test_invalid_experiments_are_rejected(changes: dict[str, object]) -> None:
    fields: dict[str, object] = {"name": "valid", "question": "q", "hypotheses": ("E1",), "priority": 1,
                                 "conditions": (INATURALIST,), "replicates": {0.0: 1}, **changes}
    with pytest.raises(ValueError):
        Experiment(**fields)  # type: ignore[arg-type]


def test_measurements_are_validated() -> None:
    with pytest.raises(ValueError):
        Measurement(0.0)
    with pytest.raises(ValueError):
        Measurement(1.0, (4, 2))


def test_protocol_does_not_load_the_index() -> None:
    code = "import sys, src.protocol; print('numba' in sys.modules, 'src.core' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["False", "False"]


def test_specs_survive_pickling_for_worker_processes() -> None:
    build = small_experiment().builds()[0]
    copy = pickle.loads(pickle.dumps(build))
    assert copy == build and copy.key == build.key and copy.streams == build.streams
