"""See docs/internals/uvar-format.md."""

import functools

lazy from file_handlers.layout_codec import load_table
lazy from utils.hash_util import murmur3_hash

lazy from .node_parameter import NodeParameter
lazy from .uvar_node import UvarNode
lazy from .uvar_types import ParamType


@functools.cache
def expression_nodes() -> dict:
    return load_table("resources/data/uvar", "expression_nodes", ValueError)


@functools.cache
def expression_parameter_names() -> dict[int, str]:
    return {murmur3_hash(name.encode("ascii")): name
            for node in expression_nodes()["nodes"].values() for name in node["parameters"]}


def expression_node(name: str, node_id: int, **values) -> UvarNode:
    node, operations = UvarNode(), expression_nodes()["operations"].get(name, [])
    node.name, node.node_id = name, node_id
    for parameter, kind in expression_nodes()["nodes"][name]["parameters"].items():
        item, value = NodeParameter(), values[parameter]
        item.name_hash, item.type = murmur3_hash(parameter.encode("ascii")), ParamType[kind]
        item.value = operations.index(value) if isinstance(value, str) else value
        node.parameters.append(item)
    return node
