"""Live in-batch retrieval diagnostics for grid-cell training."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def batch_retrieval_stats(embeddings, lat, lon, azimuth):
    # Use original GPS precision so close positions stay distinguishable.
    device = embeddings.device
    lat, lon = (torch.deg2rad(x.to(device, dtype=torch.float64)) for x in (lat, lon))
    heading = azimuth.to(device).remainder(360)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    # The haversine term is monotonic in great-circle distance.
    distance = (dlat / 2).sin().square() + (
        lat[:, None].cos() * lat[None, :].cos() * (dlon / 2).sin().square()
    )
    eligible = (heading[:, None] == heading[None, :]) & ((dlat != 0) | (dlon != 0))
    has_match = eligible.any(dim=1)
    if not has_match.any():
        return None

    target = distance.masked_fill(~eligible, torch.inf).argmin(dim=1)
    vectors = F.normalize(embeddings.float(), dim=1)
    similarity = vectors @ vectors.T
    similarity.fill_diagonal_(-torch.inf)
    target_score = similarity.gather(1, target[:, None])
    # Ties share their average rank. A collapsed encoder does not score rank 1.
    higher = (similarity > target_score).sum(dim=1)
    tied = (similarity == target_score).sum(dim=1)
    rank = (1 + higher + (tied - 1) / 2)[has_match]
    score = target_score.squeeze(1)[has_match]
    return torch.stack((
        rank.mean(), rank.min(), rank.max(),
        score.mean(), score.min(), score.max(),
        (rank <= 1).sum(), (rank <= 5).sum(), (rank <= 10).sum(),
    )).tolist(), rank.numel()


class RunningRetrieval:
    def __init__(self):
        self.queries = self.matched = self.batches = 0
        self.totals = [0.0] * 9

    def update(self, embeddings, lat, lon, azimuth):
        self.queries += embeddings.size(0)
        stats = batch_retrieval_stats(embeddings, lat, lon, azimuth)
        if stats is not None:
            values, matched = stats
            self.batches += 1
            self.matched += matched
            self.totals = [a + b for a, b in zip(self.totals, values)]

    def postfix(self):
        coverage = self.matched / max(1, self.queries)
        if not self.batches:
            return dict(rank="n/a", cos="n/a", hit="n/a", eligible=f"{coverage:.0%}")
        rank_avg, rank_min, rank_max, cos_avg, cos_min, cos_max = (
            v / self.batches for v in self.totals[:6]
        )
        hits = "/".join(f"{n / self.matched:.0%}" for n in self.totals[6:])
        return dict(
            rank=f"{rank_avg:.1f}[{rank_min:.1f},{rank_max:.1f}]",
            cos=f"{cos_avg:.3f}[{cos_min:.3f},{cos_max:.3f}]",
            hit=hits,
            eligible=f"{coverage:.0%}",
        )
