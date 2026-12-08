"""Insertion of a batch of nodes: search for candidates, neighbor selection and link pruning."""

from typing import NamedTuple

import numpy as np
from numpy import float32, int32

from src.core._distance import counted_distance
from src.core._graph import (ENTRY, NO_NODE, TOP_LAYER, GraphArrays, append_link,
                            link_count, link_limit, link_row, register_node,
                            set_links)
from src.core._jit import kernel
from src.core._search import Workspace, descend, search_layer
from src.core.types import CountArray, FloatArray, IdArray, LayerId, NodeId


class InsertSettings(NamedTuple):
    """Numbers that control how nodes are linked while they are inserted.

    Attributes
    ----------
    max_neighbors : int
        Neighbors chosen for a new node in every layer.
    candidates_bottom : int
        Candidate list size (``ef``) used while linking in layer 0.
    candidates_upper : int
        Candidate list size (``ef``) used while linking in layers 1 and above.
    metric_code : int
        Distance formula, from ``Metric.code``.
    """

    max_neighbors: int
    candidates_bottom: int
    candidates_upper: int
    metric_code: int


@kernel
def insert_batch(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, first_id: NodeId, top_layers: IdArray, settings: InsertSettings, counters: CountArray) -> None:
    """Insert consecutive nodes, one at a time, in the order given.

    Each node is registered in layers ``0`` to its top layer, walks down from
    the entry point to the layer above its top layer, and then, in each of
    its layers, is linked to the neighbors chosen among the closest nodes
    found there. The upper arrays of the graph must have been reserved for
    all the layers of the batch.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared. The vectors of the
        batch must already be in it.
    graph : GraphArrays
        Graph that receives the nodes.
    workspace : Workspace
        Scratch arrays of the search, with room for the candidate list sizes
        in ``settings``.
    first_id : NodeId
        Id of the first node of the batch. The others follow in sequence.
    top_layers : IdArray
        Top layer of each node of the batch, drawn by the level policy.
    settings : InsertSettings
        Neighbor and candidate limits.
    counters : CountArray
        Counter array created by ``new_counters``.
    """
    largest_list = max(settings.candidates_bottom, settings.candidates_upper)
    candidate_ids = np.empty(largest_list, dtype=int32)
    candidate_distances = np.empty(largest_list, dtype=float32)
    chosen_ids = np.empty(settings.max_neighbors, dtype=int32)

    for position in range(len(top_layers)):
        node_id = first_id + position
        top_layer = int(top_layers[position])
        previous_entry = int(graph.state[ENTRY])
        previous_top = int(graph.state[TOP_LAYER])
        register_node(graph, node_id, top_layer)
        if previous_entry == NO_NODE:
            continue

        entry_id = descend(vectors, graph, workspace, vectors[node_id],
                           previous_entry, previous_top, top_layer + 1,
                           settings.metric_code, counters)
        connect(vectors, graph, workspace, node_id, entry_id,
                min(top_layer, previous_top), settings, counters,
                candidate_ids, candidate_distances, chosen_ids)


@kernel
def connect(vectors: FloatArray, graph: GraphArrays, workspace: Workspace, node_id: NodeId, entry_id: NodeId, from_layer: LayerId, settings: InsertSettings, counters: CountArray, candidate_ids: IdArray, candidate_distances: FloatArray, chosen_ids: IdArray) -> None:
    """Link a node to its neighbors in every layer from ``from_layer`` to 0.

    In each layer the closest nodes are searched, the node itself is left
    out, a diverse subset becomes its neighbors, and each neighbor links back
    to it. The closest node of a layer is the entry of the layer below.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph that receives the links.
    workspace : Workspace
        Scratch arrays of the search.
    node_id : NodeId
        Node being linked, already registered.
    entry_id : NodeId
        Node of layer ``from_layer`` where the search starts.
    from_layer : LayerId
        Highest layer where the node is linked.
    settings : InsertSettings
        Neighbor and candidate limits.
    counters : CountArray
        Counter array created by ``new_counters``.
    candidate_ids : IdArray
        Work array for the candidates of one layer.
    candidate_distances : FloatArray
        Work array aligned with ``candidate_ids``.
    chosen_ids : IdArray
        Work array for the neighbors chosen in one layer.
    """
    query = vectors[node_id]
    for layer_id in range(from_layer, -1, -1):
        candidates_limit = (settings.candidates_bottom if layer_id == 0
                            else settings.candidates_upper)
        found = search_layer(vectors, graph, workspace, query, entry_id,
                             candidates_limit, layer_id,
                             settings.metric_code, counters)
        others = 0
        for position in range(found):
            other_id = int(workspace.result_ids[position])
            if other_id != node_id:
                candidate_ids[others] = other_id
                candidate_distances[others] = workspace.result_distances[position]
                others += 1

        chosen = select_neighbors(
            vectors, candidate_ids, candidate_distances, others,
            settings.max_neighbors, settings.metric_code, counters,
            chosen_ids)
        set_links(graph, node_id, layer_id, chosen_ids, chosen)
        for position in range(chosen):
            add_link(vectors, graph, int(chosen_ids[position]), layer_id,
                     node_id, settings.metric_code, counters)
        entry_id = int(candidate_ids[0])


@kernel
def select_neighbors(vectors: FloatArray, candidate_ids: IdArray, candidate_distances: FloatArray, count: int, limit: int, metric_code: int, counters: CountArray, selected_ids: IdArray) -> int:
    """Pick up to ``limit`` diverse neighbors among the candidates.

    A candidate is accepted only if it is closer to the target than to every
    neighbor already accepted. This avoids filling a node with neighbors that
    all sit on the same side, which would leave other regions of the graph
    hard to reach. Candidates are examined from the closest to the farthest.
    When there are no more candidates than ``limit``, all of them are kept.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    candidate_ids : IdArray
        Ids of the candidates, sorted from the closest to the farthest.
    candidate_distances : FloatArray
        Distance from the target to each candidate, aligned with
        ``candidate_ids``.
    count : int
        How many entries of the two arrays above are in use.
    limit : int
        Maximum number of neighbors to keep.
    metric_code : int
        Distance formula, from ``Metric.code``.
    counters : CountArray
        Counter array created by ``new_counters``.
    selected_ids : IdArray
        Output array with room for ``limit`` ids. Its first entries receive
        the selected candidates, closest first.

    Returns
    -------
    int
        How many candidates were selected.
    """
    if count <= limit:
        for position in range(count):
            selected_ids[position] = candidate_ids[position]
        return count

    selected = 0
    for position in range(count):
        candidate_id = int(candidate_ids[position])
        candidate_distance = candidate_distances[position]
        candidate_vector = vectors[candidate_id]
        is_diverse = True
        for kept in range(selected):
            distance_to_kept = counted_distance(
                vectors, int(selected_ids[kept]), candidate_vector,
                metric_code, counters)
            if distance_to_kept < candidate_distance:
                is_diverse = False
                break
        if is_diverse:
            selected_ids[selected] = candidate_id
            selected += 1
            if selected == limit:
                break
    return selected


@kernel
def add_link(vectors: FloatArray, graph: GraphArrays, owner_id: NodeId, layer_id: LayerId, new_id: NodeId, metric_code: int, counters: CountArray) -> None:
    """Give a node one more neighbor, pruning its links when they are full.

    When the node has room, the new neighbor is appended. Otherwise the
    current neighbors plus the new one are measured from the node, ordered by
    distance and reduced to the limit with ``select_neighbors``. The
    neighbors that stay are stored closest first.

    Parameters
    ----------
    vectors : FloatArray
        Matrix of the stored vectors, already prepared.
    graph : GraphArrays
        Graph to change.
    owner_id : NodeId
        Node that receives the link.
    layer_id : LayerId
        Layer of the link.
    new_id : NodeId
        Neighbor to add, present in the same layer.
    metric_code : int
        Distance formula, from ``Metric.code``.
    counters : CountArray
        Counter array created by ``new_counters``.
    """
    count = link_count(graph, owner_id, layer_id)
    limit = link_limit(graph, layer_id)
    if count < limit:
        append_link(graph, owner_id, layer_id, new_id)
        return

    row = link_row(graph, owner_id, layer_id)
    owner_vector = vectors[owner_id]
    ids = np.empty(limit + 1, dtype=np.int32)
    distances = np.empty(limit + 1, dtype=np.float32)
    for position in range(limit):
        ids[position] = row[position]
    ids[limit] = new_id
    for position in range(limit + 1):
        distances[position] = counted_distance(
            vectors, int(ids[position]), owner_vector, metric_code, counters)

    order = np.argsort(distances)
    kept_ids = np.empty(limit, dtype=np.int32)
    kept = select_neighbors(vectors, ids[order], distances[order],
                            limit + 1, limit, metric_code, counters,
                            kept_ids)
    set_links(graph, owner_id, layer_id, kept_ids, kept)
