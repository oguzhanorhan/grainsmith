"""Adapters from grainsmith tessellations to the twin engine's input records."""
from __future__ import annotations

import numpy as np

from grainsmith.tessellation.twins.engine import Envelope, FaceN


def envelopes_from_cells(tess) -> list[Envelope]:
    """TRD envelopes of a polytope tessellation (``FlatTessellation`` / ``PowerTessellation``):
    one :class:`Envelope` per cell, faces = the cell's exact polygons (absolute
    coordinates, outward normals, neighbour id; periodic partners are matched later)."""
    seeds = tess.seeds
    envs = []
    for i, cell in enumerate(tess.cells):
        faces = []
        for f in cell.faces:
            nn = np.asarray(f.unit_normal, dtype=np.float64)
            P = np.asarray(f.vertices, dtype=np.float64)
            faces.append(FaceN(nn, float(np.mean(P @ nn)), P, int(f.neighbor_id)))
        envs.append(Envelope(i, faces, np.asarray(seeds[i], dtype=np.float64).copy(),
                             float(cell.volume)))
    return envs
