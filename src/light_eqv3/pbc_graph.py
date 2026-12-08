"""Periodic boundary condition (PBC) neighbor graph construction and differentiable displacement vectors.

Follows the standard target-reduction sign convention:
    row, col = edge_index   # row = source atom, col = target atom
    edge_distance_vec = pos[row] - pos[col] + cell_offsets @ cell
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

_SHIFT_CACHE: Dict[Tuple[str, int, int, int], torch.Tensor] = {}


def _get_cached_shifts(r0: int, r1: int, r2: int, device: torch.device) -> torch.Tensor:
    key = (str(device), r0, r1, r2)
    cached = _SHIFT_CACHE.get(key)
    if cached is None:
        a0 = torch.arange(-r0, r0 + 1, device=device, dtype=torch.long)
        a1 = torch.arange(-r1, r1 + 1, device=device, dtype=torch.long)
        a2 = torch.arange(-r2, r2 + 1, device=device, dtype=torch.long)
        cached = torch.cartesian_prod(a0, a1, a2).contiguous()
        _SHIFT_CACHE[key] = cached
    return cached


@torch.no_grad()
def _single_system_pbc_edges(
    pos: torch.Tensor,
    cell: torch.Tensor,
    cutoff: float,
    max_neighbors: int,
    pbc: Optional[object] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute distance-sorted periodic neighbor edges for a single structure."""
    device = pos.device
    n_atoms = pos.shape[0]
    if n_atoms == 0:
        return (
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0, 3), dtype=torch.long, device=device),
        )

    work_dtype = pos.dtype if pos.dtype in (torch.float32, torch.float64) else torch.float32
    pos_d = pos.detach().to(work_dtype)
    cell_d = cell.detach().to(work_dtype)

    if pbc is None:
        pbc_flags = (True, True, True)
    elif isinstance(pbc, (tuple, list)):
        pbc_flags = (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))
    else:
        pbc_l = pbc.detach().cpu().tolist()
        pbc_flags = (bool(pbc_l[0]), bool(pbc_l[1]), bool(pbc_l[2]))

    if any(pbc_flags):
        c_cpu = cell_d.cpu()
        c0, c1, c2 = c_cpu[0], c_cpu[1], c_cpu[2]
        cr12 = torch.linalg.cross(c1, c2, dim=0)
        cr20 = torch.linalg.cross(c2, c0, dim=0)
        cr01 = torch.linalg.cross(c0, c1, dim=0)
        vol = max(abs(float(torch.dot(c0, cr12).item())), 1e-12)
        ih = (
            float(torch.linalg.vector_norm(cr12).item()) / vol,
            float(torch.linalg.vector_norm(cr20).item()) / vol,
            float(torch.linalg.vector_norm(cr01).item()) / vol,
        )
        reps = (
            min(12, int(math.ceil(cutoff * ih[0] + 1e-5))) if pbc_flags[0] else 0,
            min(12, int(math.ceil(cutoff * ih[1] + 1e-5))) if pbc_flags[1] else 0,
            min(12, int(math.ceil(cutoff * ih[2] + 1e-5))) if pbc_flags[2] else 0,
        )
    else:
        reps = (0, 0, 0)

    shifts = _get_cached_shifts(reps[0], reps[1], reps[2], device)
    shift_cart = shifts.to(work_dtype) @ cell_d

    base_diff = pos_d[:, None, :] - pos_d[None, :, :]
    cutoff_sq = float(cutoff) ** 2

    n_shifts = shifts.shape[0]
    elem_bytes = 8 if work_dtype == torch.float64 else 4
    bytes_per_shift = max(1, n_atoms * n_atoms * 3 * elem_bytes)
    shift_chunk_size = max(1, min(n_shifts, (32 * 1024 * 1024) // bytes_per_shift))

    if shift_chunk_size >= n_shifts:
        vec = base_diff.unsqueeze(0) + shift_cart[:, None, None, :]
        dist2_all = (vec * vec).sum(dim=-1)
        mask = (dist2_all > 1e-12) & (dist2_all <= cutoff_sq)
        idx = torch.nonzero(mask, as_tuple=False)
        if idx.numel() == 0:
            return (
                torch.zeros((2, 0), dtype=torch.long, device=device),
                torch.zeros((0, 3), dtype=torch.long, device=device),
            )
        src = idx[:, 1]
        dst = idx[:, 2]
        offsets = shifts[idx[:, 0]]
        dist2 = dist2_all[idx[:, 0], src, dst]
    else:
        src_chunks, dst_chunks, off_chunks, dist2_chunks = [], [], [], []
        for s_start in range(0, n_shifts, shift_chunk_size):
            s_end = min(n_shifts, s_start + shift_chunk_size)
            sc = shift_cart[s_start:s_end]
            vec = base_diff.unsqueeze(0) + sc[:, None, None, :]
            d2 = (vec * vec).sum(dim=-1)
            mask = (d2 > 1e-12) & (d2 <= cutoff_sq)
            idx = torch.nonzero(mask, as_tuple=False)
            if idx.numel() == 0:
                continue
            s_idx = idx[:, 0] + s_start
            src_chunks.append(idx[:, 1])
            dst_chunks.append(idx[:, 2])
            off_chunks.append(shifts[s_idx])
            dist2_chunks.append(d2[idx[:, 0], idx[:, 1], idx[:, 2]])
        if not src_chunks:
            return (
                torch.zeros((2, 0), dtype=torch.long, device=device),
                torch.zeros((0, 3), dtype=torch.long, device=device),
            )
        src = torch.cat(src_chunks, dim=0)
        dst = torch.cat(dst_chunks, dim=0)
        offsets = torch.cat(off_chunks, dim=0)
        dist2 = torch.cat(dist2_chunks, dim=0)

    comp_key = dst.to(torch.float64) * 2048.0 + dist2.to(torch.float64)
    order = torch.argsort(comp_key)
    src = src[order]
    dst = dst[order]
    offsets = offsets[order]

    if max_neighbors > 0 and src.numel() > 0:
        counts = torch.bincount(dst, minlength=n_atoms)
        starts = torch.cumsum(counts, dim=0) - counts
        rank_in_dst = torch.arange(dst.numel(), device=device) - starts[dst]
        keep = rank_in_dst < max_neighbors
        src = src[keep]
        dst = dst[keep]
        offsets = offsets[keep]

    edge_index = torch.stack([src, dst], dim=0).long()
    return edge_index, offsets.long()


def build_pbc_graph(
    pos: torch.Tensor,
    cell: torch.Tensor,
    natoms: torch.Tensor,
    cutoff: float,
    max_neighbors: int = 300,
    pbc: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build batched periodic neighbor topology."""
    device = pos.device
    batch_size = int(natoms.shape[0])
    if batch_size == 1:
        pbc_0 = pbc[0] if pbc is not None else None
        ei, co = _single_system_pbc_edges(pos, cell[0], cutoff=cutoff, max_neighbors=max_neighbors, pbc=pbc_0)
        neighbors = torch.tensor([ei.shape[1]], dtype=torch.long, device=device)
        return ei, co, neighbors

    edge_indices = []
    offsets_list = []
    neighbors_list = []

    offset_atom = 0
    natoms_cpu = natoms.detach().cpu().tolist()
    pbc_cpu = pbc.detach().cpu().tolist() if pbc is not None else None
    for b in range(batch_size):
        n = int(natoms_cpu[b])
        pos_b = pos[offset_atom : offset_atom + n]
        cell_b = cell[b]
        pbc_b = pbc_cpu[b] if pbc_cpu is not None else None
        ei, co = _single_system_pbc_edges(pos_b, cell_b, cutoff=cutoff, max_neighbors=max_neighbors, pbc=pbc_b)
        edge_indices.append(ei + offset_atom)
        offsets_list.append(co)
        neighbors_list.append(ei.shape[1])
        offset_atom += n

    edge_index = (
        torch.cat(edge_indices, dim=1)
        if edge_indices
        else torch.zeros((2, 0), dtype=torch.long, device=device)
    )
    cell_offsets = (
        torch.cat(offsets_list, dim=0)
        if offsets_list
        else torch.zeros((0, 3), dtype=torch.long, device=device)
    )
    neighbors = torch.tensor(neighbors_list, dtype=torch.long, device=device)
    return edge_index, cell_offsets, neighbors


def compute_pbc_edge_vectors(
    pos: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    cell_offsets: torch.Tensor,
    neighbors: Optional[torch.Tensor] = None,
    batch: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable edge distances and displacement vectors without host-device synchronization."""
    row, col = edge_index[0], edge_index[1]
    if cell.shape[0] == 1:
        offsets_cart = torch.matmul(cell_offsets.to(dtype=pos.dtype), cell[0].to(dtype=pos.dtype))
    elif batch is not None:
        edge_cells = torch.index_select(cell, 0, batch[row])
        offsets_cart = torch.bmm(
            cell_offsets.to(dtype=pos.dtype).unsqueeze(1),
            edge_cells.to(dtype=pos.dtype),
        ).squeeze(1)
    else:
        assert neighbors is not None
        edge_cells = torch.repeat_interleave(cell, neighbors, dim=0)
        offsets_cart = torch.bmm(
            cell_offsets.to(dtype=pos.dtype).unsqueeze(1),
            edge_cells.to(dtype=pos.dtype),
        ).squeeze(1)
    edge_distance_vec = pos[row] - pos[col] + offsets_cart
    edge_distance = torch.linalg.vector_norm(edge_distance_vec, dim=-1)
    return edge_distance, edge_distance_vec
