from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from macro_place.benchmark import Benchmark


class OptimConfig:
    def __init__(self):
        self.num_steps = 100
        self.lr = 0.06
        self.anchor_weight = 12.0
        self.density_weight = 2.0
        self.overlap_weight = 0.20
        self.trust_weight = 0.75
        self.density_sigma_scale = 0.85
        self.top_frac = 0.10
        self.legalize_passes = 18
        self.legalize_pair_limit = 150000
        self.gap = 1e-3
        self.move_soft_macros = True
        self.soft_follow_weight = 0.35
        self.soft_k_nearest = 3


class ConvexSeededPlacer:
    def __init__(self, config: OptimConfig | None = None):
        self.cfg = config or OptimConfig()

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        placement = benchmark.macro_positions.clone()
        seed = benchmark.macro_positions.clone()
        sizes = benchmark.macro_sizes

        movable = benchmark.get_movable_mask()
        hard_mask = benchmark.get_hard_macro_mask()
        soft_mask = benchmark.get_soft_macro_mask()

        movable_hard = movable & hard_mask
        movable_soft = movable & soft_mask

        hard_idx = torch.where(movable_hard)[0]
        soft_idx = torch.where(movable_soft)[0]

        if hard_idx.numel() == 0:
            return self._final_clamp(placement, benchmark)

        # Optimize only movable hard macros continuously.
        x = placement[hard_idx].clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=self.cfg.lr)

        initial_hard = seed[hard_idx].clone().detach()
        hard_sizes = sizes[hard_idx]

        # Slightly reduce step size over time.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(self.cfg.num_steps, 1), eta_min=self.cfg.lr * 0.2
        )

        for _ in range(self.cfg.num_steps):
            opt.zero_grad(set_to_none=True)

            # Keep hard macros inside legal canvas during optimization.
            x_clamped = self._clamp_centers(x, hard_sizes, benchmark)

            # 1) Anchor to seed positions (wirelength surrogate)
            anchor_loss = ((x_clamped - initial_hard) ** 2).sum(dim=1).mean()

            # 2) Trust region (penalize large movement from current tensor x)
            trust_loss = ((x - x_clamped) ** 2).sum(dim=1).mean()

            # 3) Smooth density model
            density_loss = self._smooth_density_loss(
                x_clamped, hard_sizes, benchmark
            )

            # 4) Soft overlap discouragement
            overlap_loss = self._smooth_overlap_loss(
                x_clamped, hard_sizes, pair_limit=self.cfg.legalize_pair_limit
            )

            loss = (
                self.cfg.anchor_weight * anchor_loss
                + self.cfg.trust_weight * trust_loss
                + self.cfg.density_weight * density_loss
                + self.cfg.overlap_weight * overlap_loss
            )

            loss.backward()
            opt.step()
            scheduler.step()

        # Write optimized hard positions back.
        with torch.no_grad():
            placement[hard_idx] = self._clamp_centers(x.detach(), hard_sizes, benchmark)

        # Let soft macros follow nearby hard macros a little.
        if self.cfg.move_soft_macros and soft_idx.numel() > 0 and hard_idx.numel() > 0:
            placement = self._follow_soft_macros(
                placement, seed, sizes, hard_idx, soft_idx, benchmark
            )

        # Exact hard-macro legalization.
        placement = self._legalize_hard_macros(
            placement, sizes, movable_hard, hard_mask, benchmark
        )

        # Final cleanup.
        placement = self._final_clamp(placement, benchmark)
        return placement

    # ------------------------------------------------------------------
    # Objective terms
    # ------------------------------------------------------------------

    def _smooth_density_loss(
        self,
        hard_pos: torch.Tensor,
        hard_sizes: torch.Tensor,
        benchmark: Benchmark,
    ) -> torch.Tensor:
        """
        Smooth density using Gaussian area deposition on benchmark bins.
        We penalize the heaviest bins more strongly, roughly mimicking
        a top-k dense-cell style objective.
        """
        device = hard_pos.device
        dtype = hard_pos.dtype

        rows = int(benchmark.grid_rows)
        cols = int(benchmark.grid_cols)

        cell_w = float(benchmark.canvas_width) / cols
        cell_h = float(benchmark.canvas_height) / rows
        cell_area = cell_w * cell_h

        xs = (torch.arange(cols, device=device, dtype=dtype) + 0.5) * cell_w
        ys = (torch.arange(rows, device=device, dtype=dtype) + 0.5) * cell_h
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [rows, cols]

        occ = torch.zeros((rows, cols), device=device, dtype=dtype)

        sigma_x = torch.clamp(
            hard_sizes[:, 0] * self.cfg.density_sigma_scale,
            min=max(cell_w * 0.5, 1e-3),
        )
        sigma_y = torch.clamp(
            hard_sizes[:, 1] * self.cfg.density_sigma_scale,
            min=max(cell_h * 0.5, 1e-3),
        )
        area = hard_sizes[:, 0] * hard_sizes[:, 1]

        dx = (gx.unsqueeze(0) - hard_pos[:, 0:1, None]) / sigma_x[:, None, None]
        dy = (gy.unsqueeze(0) - hard_pos[:, 1:2, None]) / sigma_y[:, None, None]
        kernel = torch.exp(-0.5 * (dx * dx + dy * dy))
        denom = kernel.sum(dim=(1, 2)).clamp(min=1e-9)
        occ = (area[:, None, None] * kernel / denom[:, None, None]).sum(dim=0)

        density = occ / max(cell_area, 1e-9)

        flat = density.flatten()
        k = max(1, int(math.ceil(self.cfg.top_frac * flat.numel())))
        topv = torch.topk(flat, k=k, largest=True).values

        # Penalize only overflow above average load, with extra emphasis on top bins.
        target = flat.mean().detach()
        return F.relu(topv - target).pow(2).mean()

    def _smooth_overlap_loss(
        self,
        pos: torch.Tensor,
        sizes: torch.Tensor,
        pair_limit: int = 150000,
    ) -> torch.Tensor:
        """
        Differentiable overlap surrogate:
        positive when rectangles intrude in x and y.
        Uses softplus to smooth the max(0, overlap) operation.
        """
        n = pos.shape[0]
        if n <= 1:
            return pos.new_tensor(0.0)

        # To keep runtime bounded, optionally subsample pairs.
        total_pairs = n * (n - 1) // 2
        if total_pairs > pair_limit:
            # Sample deterministic-ish subset of pairs by strides.
            step = max(1, total_pairs // pair_limit)
            pairs_i = []
            pairs_j = []
            counter = 0
            for i in range(n):
                for j in range(i + 1, n):
                    if counter % step == 0:
                        pairs_i.append(i)
                        pairs_j.append(j)
                    counter += 1
            i_idx = torch.tensor(pairs_i, device=pos.device, dtype=torch.long)
            j_idx = torch.tensor(pairs_j, device=pos.device, dtype=torch.long)
        else:
            i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=pos.device)

        dx = torch.abs(pos[i_idx, 0] - pos[j_idx, 0])
        dy = torch.abs(pos[i_idx, 1] - pos[j_idx, 1])

        req_x = 0.5 * (sizes[i_idx, 0] + sizes[j_idx, 0])
        req_y = 0.5 * (sizes[i_idx, 1] + sizes[j_idx, 1])

        ox = F.softplus(req_x - dx, beta=8.0)
        oy = F.softplus(req_y - dy, beta=8.0)

        return (ox * oy).mean()

    # ------------------------------------------------------------------
    # Soft macro adjustment
    # ------------------------------------------------------------------

    def _follow_soft_macros(
        self,
        placement: torch.Tensor,
        seed: torch.Tensor,
        sizes: torch.Tensor,
        hard_idx: torch.Tensor,
        soft_idx: torch.Tensor,
        benchmark: Benchmark,
    ) -> torch.Tensor:
        """
        Move soft macros partway toward the displacement of nearby hard macros.
        This is a cheap substitute for net-aware soft-macro optimization.
        """
        hard_seed = seed[hard_idx]
        hard_now = placement[hard_idx]
        hard_delta = hard_now - hard_seed

        if hard_idx.numel() == 0:
            return placement

        k = min(self.cfg.soft_k_nearest, hard_idx.numel())

        for s in soft_idx.tolist():
            s_seed = seed[s].unsqueeze(0)  # [1, 2]
            d2 = ((hard_seed - s_seed) ** 2).sum(dim=1)
            _, nn = torch.topk(d2, k=k, largest=False)

            # Distance-weighted average hard displacement.
            w = 1.0 / d2[nn].clamp(min=1e-6)
            w = w / w.sum()
            delta = (w[:, None] * hard_delta[nn]).sum(dim=0)

            placement[s] = placement[s] + self.cfg.soft_follow_weight * delta

        placement[soft_idx] = self._clamp_centers(
            placement[soft_idx], sizes[soft_idx], benchmark
        )
        return placement

    # ------------------------------------------------------------------
    # Legalization
    # ------------------------------------------------------------------

    def _legalize_hard_macros(
        self,
        placement: torch.Tensor,
        sizes: torch.Tensor,
        movable_hard_mask: torch.Tensor,
        hard_mask: torch.Tensor,
        benchmark: Benchmark,
    ) -> torch.Tensor:
        """
        Exact pairwise hard-macro legalization by iterative push-apart sweeps.

        Strategy:
        - Clamp all hard macros to bounds.
        - Repeatedly detect hard-hard overlaps.
        - Push movable macros apart along the axis of smaller penetration.
        - Respect fixed hard macros.
        - Re-clamp after each pass.

        This is not globally optimal, but it is simple and robust.
        """
        hard_all = torch.where(hard_mask)[0].tolist()
        if not hard_all:
            return placement

        gap = self.cfg.gap
        hard_pos = self._clamp_centers(placement[hard_all], sizes[hard_all], benchmark).tolist()
        hard_sizes = sizes[hard_all].tolist()
        movable_local = [bool(movable_hard_mask[idx].item()) for idx in hard_all]
        ordered = sorted(
            range(len(hard_all)),
            key=lambda idx: -(hard_sizes[idx][0] * hard_sizes[idx][1]),
        )

        for _ in range(self.cfg.legalize_passes):
            changed = False

            for ii in range(len(ordered)):
                i = ordered[ii]
                xi, yi = hard_pos[i]
                wi, hi = hard_sizes[i]
                move_i = movable_local[i]

                for jj in range(ii + 1, len(ordered)):
                    j = ordered[jj]
                    xj, yj = hard_pos[j]
                    wj, hj = hard_sizes[j]

                    dx = xj - xi
                    dy = yj - yi

                    need_x = 0.5 * (wi + wj) + gap
                    need_y = 0.5 * (hi + hj) + gap

                    pen_x = need_x - abs(dx)
                    pen_y = need_y - abs(dy)

                    if pen_x <= 0 or pen_y <= 0:
                        continue

                    # There is an overlap. Resolve on the easier axis.
                    changed = True

                    move_j = movable_local[j]

                    if not move_i and not move_j:
                        # Should not happen for a legal benchmark, but skip safely.
                        continue

                    sep_axis_x = pen_x < pen_y

                    if sep_axis_x:
                        sign = 1.0 if dx >= 0 else -1.0
                        shift = pen_x + gap
                        if move_i and move_j:
                            hard_pos[i][0] -= 0.5 * sign * shift
                            hard_pos[j][0] += 0.5 * sign * shift
                        elif move_i:
                            hard_pos[i][0] -= sign * shift
                        else:
                            hard_pos[j][0] += sign * shift
                    else:
                        sign = 1.0 if dy >= 0 else -1.0
                        shift = pen_y + gap
                        if move_i and move_j:
                            hard_pos[i][1] -= 0.5 * sign * shift
                            hard_pos[j][1] += 0.5 * sign * shift
                        elif move_i:
                            hard_pos[i][1] -= sign * shift
                        else:
                            hard_pos[j][1] += sign * shift

                    # Re-clamp affected macros immediately.
                    hard_pos[i][0], hard_pos[i][1] = self._clamp_center_point(
                        hard_pos[i][0], hard_pos[i][1], wi, hi, benchmark
                    )
                    hard_pos[j][0], hard_pos[j][1] = self._clamp_center_point(
                        hard_pos[j][0], hard_pos[j][1], wj, hj, benchmark
                    )
                    xi, yi = hard_pos[i]

            if not changed:
                break

        placement = placement.clone()
        placement[hard_all] = placement.new_tensor(hard_pos)

        if self._count_hard_overlaps(
            hard_pos, hard_sizes, list(range(len(hard_all)))
        ) > 0:
            placement = self._repair_hard_overlaps(
                placement, sizes, movable_hard_mask, hard_mask, benchmark
            )

        return placement

    def _repair_hard_overlaps(
        self,
        placement: torch.Tensor,
        sizes: torch.Tensor,
        movable_hard_mask: torch.Tensor,
        hard_mask: torch.Tensor,
        benchmark: Benchmark,
    ) -> torch.Tensor:
        """
        Rebuild movable hard-macro locations one-by-one near their targets.

        The pairwise push-apart sweep is fast and usually sufficient, but it can
        stall with tiny residual overlaps. This pass places large macros first
        and searches for the nearest legal spot against already placed hard
        macros. If that still fails on designs without fixed hard macros, fall
        back to simple shelf packing to guarantee a valid layout.
        """
        out = placement.clone()
        pos_rows = out.tolist()
        size_rows = sizes.tolist()
        hard_all = torch.where(hard_mask)[0].tolist()
        movable_hard = [i for i in hard_all if movable_hard_mask[i].item()]
        fixed_hard = [i for i in hard_all if not movable_hard_mask[i].item()]

        placed_pos = [pos_rows[i][:] for i in fixed_hard]
        placed_sizes = [size_rows[i][:] for i in fixed_hard]
        order = sorted(
            movable_hard,
            key=lambda i: (
                -(size_rows[i][0] * size_rows[i][1]),
                pos_rows[i][1],
                pos_rows[i][0],
            ),
        )

        for idx in order:
            spot = self._nearest_legal_center(
                pos_rows[idx], size_rows[idx], placed_pos, placed_sizes, benchmark
            )
            if spot is None:
                if not fixed_hard:
                    return self._shelfpack_hard_macros(out, sizes, hard_all, benchmark)
                continue
            pos_rows[idx] = spot
            placed_pos.append(spot)
            placed_sizes.append(size_rows[idx])

        if self._count_hard_overlaps(pos_rows, size_rows, hard_all) > 0 and not fixed_hard:
            return self._shelfpack_hard_macros(out, sizes, hard_all, benchmark)
        out[hard_all] = out.new_tensor([pos_rows[i] for i in hard_all])
        return out

    def _nearest_legal_center(
        self,
        target: list[float],
        size: list[float],
        placed_pos: list[list[float]],
        placed_sizes: list[list[float]],
        benchmark: Benchmark,
    ) -> list[float] | None:
        target = list(self._clamp_center_point(target[0], target[1], size[0], size[1], benchmark))
        if self._is_legal_center(target, size, placed_pos, placed_sizes):
            return target

        gap = max(self.cfg.gap, 1e-3)
        w = size[0]
        h = size[1]
        target_x = target[0]
        target_y = target[1]
        x_min = 0.5 * w
        y_min = 0.5 * h
        x_max = benchmark.canvas_width - x_min
        y_max = benchmark.canvas_height - y_min

        xs = [target_x, x_min, x_max]
        ys = [target_y, y_min, y_max]

        for (px, py), (pw, ph) in zip(placed_pos, placed_sizes):
            sep_x = 0.5 * (pw + w) + gap
            sep_y = 0.5 * (ph + h) + gap
            xs.extend((min(max(px - sep_x, x_min), x_max), min(max(px + sep_x, x_min), x_max)))
            ys.extend((min(max(py - sep_y, y_min), y_max), min(max(py + sep_y, y_min), y_max)))

        xs = sorted(
            {round(float(x), 4) for x in xs},
            key=lambda x: abs(x - target_x),
        )[:48]
        ys = sorted(
            {round(float(y), 4) for y in ys},
            key=lambda y: abs(y - target_y),
        )[:48]

        best = None
        best_score = float("inf")
        for x in xs:
            for y in ys:
                cand = [x, y]
                if not self._is_legal_center(cand, size, placed_pos, placed_sizes):
                    continue
                score = (x - target_x) ** 2 + (y - target_y) ** 2
                if score < best_score:
                    best = cand
                    best_score = score

        if best is not None:
            return best

        step = max(min(w, h) * 0.35, min(benchmark.canvas_width, benchmark.canvas_height) / 96.0)
        for ring in range(1, 64):
            for k in range(24):
                angle = 2.0 * math.pi * k / 24.0
                x = min(max(target_x + ring * step * math.cos(angle), x_min), x_max)
                y = min(max(target_y + ring * step * math.sin(angle), y_min), y_max)
                cand = [x, y]
                if self._is_legal_center(cand, size, placed_pos, placed_sizes):
                    return cand

        return None

    def _is_legal_center(
        self,
        point: list[float],
        size: list[float],
        placed_pos: list[list[float]],
        placed_sizes: list[list[float]],
    ) -> bool:
        if not placed_pos:
            return True

        gap = max(self.cfg.gap, 1e-3)
        px, py = point
        w, h = size
        for (ox, oy), (ow, oh) in zip(placed_pos, placed_sizes):
            sep_x = 0.5 * (ow + w) + gap
            sep_y = 0.5 * (oh + h) + gap
            if abs(px - ox) < sep_x and abs(py - oy) < sep_y:
                return False
        return True

    def _count_hard_overlaps(
        self,
        placement: torch.Tensor | list[list[float]],
        sizes: torch.Tensor | list[list[float]],
        hard_indices: list[int],
    ) -> int:
        if isinstance(placement, torch.Tensor):
            pos_rows = placement.tolist()
        else:
            pos_rows = placement
        if isinstance(sizes, torch.Tensor):
            size_rows = sizes.tolist()
        else:
            size_rows = sizes

        count = 0
        for ii, i in enumerate(hard_indices):
            xi, yi = pos_rows[i]
            wi, hi = size_rows[i]
            for j in hard_indices[ii + 1 :]:
                xj, yj = pos_rows[j]
                wj, hj = size_rows[j]
                if abs(xi - xj) < 0.5 * (wi + wj) and abs(yi - yj) < 0.5 * (hi + hj):
                    count += 1
        return count

    def _shelfpack_hard_macros(
        self,
        placement: torch.Tensor,
        sizes: torch.Tensor,
        hard_indices: list[int],
        benchmark: Benchmark,
    ) -> torch.Tensor:
        out = placement.clone()
        gap = max(self.cfg.gap, 1e-3)
        canvas_w = benchmark.canvas_width
        canvas_h = benchmark.canvas_height
        order = sorted(
            hard_indices,
            key=lambda i: (-sizes[i, 1].item(), placement[i, 1].item(), placement[i, 0].item()),
        )

        cursor_x = 0.0
        cursor_y = 0.0
        row_height = 0.0

        for idx in order:
            w = sizes[idx, 0].item()
            h = sizes[idx, 1].item()

            if cursor_x + w > canvas_w:
                cursor_x = 0.0
                cursor_y += row_height + gap
                row_height = 0.0

            y = min(canvas_h - 0.5 * h, cursor_y + 0.5 * h)
            out[idx, 0] = cursor_x + 0.5 * w
            out[idx, 1] = y

            cursor_x += w + gap
            row_height = max(row_height, h)

        return out

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _clamp_centers(
        self,
        pos: torch.Tensor,
        sizes: torch.Tensor,
        benchmark: Benchmark,
    ) -> torch.Tensor:
        """
        Clamp center coordinates so each rectangle lies fully within the canvas.
        """
        x_min = sizes[:, 0] * 0.5
        y_min = sizes[:, 1] * 0.5
        x_max = benchmark.canvas_width - x_min
        y_max = benchmark.canvas_height - y_min

        x = torch.maximum(torch.minimum(pos[:, 0], x_max), x_min)
        y = torch.maximum(torch.minimum(pos[:, 1], y_max), y_min)
        return torch.stack((x, y), dim=1)

    def _clamp_center_point(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        benchmark: Benchmark,
    ) -> tuple[float, float]:
        x_min = 0.5 * w
        y_min = 0.5 * h
        x_max = benchmark.canvas_width - x_min
        y_max = benchmark.canvas_height - y_min
        return min(max(x, x_min), x_max), min(max(y, y_min), y_max)

    def _final_clamp(self, placement: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
        return self._clamp_centers(placement, benchmark.macro_sizes, benchmark)

class Placer(ConvexSeededPlacer):
    pass