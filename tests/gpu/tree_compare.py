"""Compare all SLiM tree tables without re-encoding metadata."""
import json


def raw_tables(ts):
    # SLiM can write metadata codecs unknown to the local Python tskit.
    import _tskit
    result = _tskit.TableCollection(ts.sequence_length)
    ts._ll_tree_sequence.dump_tables(result)
    return result


def stable_provenance(tree):
    """Still check the SLiM script, arguments, seed, versions and events."""
    for record in tree.provenances():
        data = json.loads(record.record)
        if data.get("software", {}).get("name") == "SLiM":
            data.pop("resources", None)
            command = data.get("parameters", {}).get("command")
            if isinstance(command, list) and command:
                command[0] = "slim"
        yield data


def equivalent_trees(stock, gpu):
    import tskit
    try:
        left, right = tskit.load(stock), tskit.load(gpu)
        return bool(raw_tables(left).equals(raw_tables(right), ignore_provenance=True)
                    and list(stable_provenance(left)) == list(stable_provenance(right)))
    except (tskit.FileFormatError, tskit.LibraryError) as exc:
        raise ValueError(f"Cannot compare {stock} and {gpu}: {exc}") from exc


def differing_unused_coordinates(stock, gpu):
    """Diagnose a failed nonspatial comparison without changing its verdict.

    A positive count requires that *only* the location column differs. Use
    a separate in-memory copy, retaining the original location offsets, all
    metadata, and every other column. Requires SLiM 6 metadata support.
    """
    import numpy as np
    import tskit
    left, right = tskit.load(stock), tskit.load(gpu)
    for tree in (left, right):
        metadata = tree.metadata
        if not isinstance(metadata, dict) or metadata.get("SLiM", {}).get("spatial_dimensionality") != "":
            return 0
    if list(stable_provenance(left)) != list(stable_provenance(right)):
        return 0
    a, b = left.tables.individuals, right.tables.individuals
    if not np.array_equal(a.location_offset, b.location_offset):
        return 0
    count = np.count_nonzero(a.location.view(np.uint64) != b.location.view(np.uint64))
    if count:
        diagnostic = left.dump_tables()
        diagnostic.individuals.location = b.location
        if diagnostic.equals(right.tables, ignore_provenance=True):
            return int(count)
    return 0
