import torch
import torch.nn.functional as F


# -------------------------------------------------------------------------
# Metadata weight functions
# -------------------------------------------------------------------------

def circular_azimuth_difference(azimuth1, azimuth2):
    """
    Smallest angular difference between two azimuths.

    Examples:
        10° and 20°  -> 10°
        350° and 10° -> 20°

    Args:
        azimuth1: Tensor containing azimuths in degrees.
        azimuth2: Tensor containing azimuths in degrees.

    Returns:
        Tensor containing angular differences in [0, 180].
    """

    diff = torch.remainder(
        torch.abs(azimuth1 - azimuth2),
        360.0,
    )

    return torch.minimum(
        diff,
        360.0 - diff,
    )


def azimuth_weight(delta_azimuth):
    """
    Similarity weight caused by azimuth difference.

    Formula from the current measurements:

        w = max(0, 1 - 0.01454 * delta_azimuth)
    """

    return torch.clamp(
        1.0 - 0.01454 * delta_azimuth,
        min=0.0,
        max=1.0,
    )


def sideways_weight(distance):
    """
    Similarity weight caused by sideways movement.

    Formula from the current measurements:

        w = max(0, 1 - 0.004258 * distance)

    distance is in metres.
    """

    return torch.clamp(
        1.0 - 0.004258 * distance,
        min=0.0,
        max=1.0,
    )


def forward_backward_weight(distance):
    """
    Approximate forward/backward similarity curve.

    Current measured points:

          0 m -> 1.0000
         10 m -> 0.8572
         30 m -> 0.6308
         50 m -> 0.5242
        200 m -> 0.1923

    Piecewise-linear interpolation is used between these points.

    Beyond 200 m, the final segment is extrapolated downward
    and clamped to zero.
    """

    distance = torch.abs(distance)

    result = torch.empty_like(distance)

    # 0 -> 10 m
    mask = distance <= 10.0

    result[mask] = (
        1.0
        + (0.8572 - 1.0)
        * (distance[mask] / 10.0)
    )

    # 10 -> 30 m
    mask = (
        (distance > 10.0)
        & (distance <= 30.0)
    )

    result[mask] = (
        0.8572
        + (0.6308 - 0.8572)
        * ((distance[mask] - 10.0) / 20.0)
    )

    # 30 -> 50 m
    mask = (
        (distance > 30.0)
        & (distance <= 50.0)
    )

    result[mask] = (
        0.6308
        + (0.5242 - 0.6308)
        * ((distance[mask] - 30.0) / 20.0)
    )

    # 50 -> 200 m
    mask = (
        (distance > 50.0)
        & (distance <= 200.0)
    )

    result[mask] = (
        0.5242
        + (0.1923 - 0.5242)
        * ((distance[mask] - 50.0) / 150.0)
    )

    # > 200 m
    mask = distance > 200.0

    slope = (
        (0.1923 - 0.5242)
        / (200.0 - 50.0)
    )

    result[mask] = (
        0.1923
        + slope * (distance[mask] - 200.0)
    )

    return torch.clamp(
        result,
        min=0.0,
        max=1.0,
    )


# -------------------------------------------------------------------------
# Combined metadata similarity
# -------------------------------------------------------------------------

def metadata_similarity_weight(
    sideways_distance,
    forward_backward_distance,
    azimuth1,
    azimuth2,
):
    """
    Calculate the combined metadata-derived similarity weight.

    Formula:

        w =
            w_azimuth
            * w_sideways
            * w_forward_backward

    Returns values in [0, 1].
    """

    delta_azimuth = circular_azimuth_difference(
        azimuth1,
        azimuth2,
    )

    w_azimuth = azimuth_weight(
        delta_azimuth,
    )

    w_sideways = sideways_weight(
        torch.abs(sideways_distance),
    )

    w_forward = forward_backward_weight(
        torch.abs(forward_backward_distance),
    )

    weight = (
        w_azimuth
        * w_sideways
        * w_forward
    )

    return torch.clamp(
        weight,
        min=0.0,
        max=1.0,
    )


# -------------------------------------------------------------------------
# Weighted contrastive loss
# -------------------------------------------------------------------------

def weighted_contrastive_loss(
    z1,
    z2,
    weight,
    margin=1.0,
):
    """
    Continuous weighted contrastive loss.

    Formula:

        L =
            0.5 * w * D^2
            +
            0.5 * (1-w) * max(0, margin-D)^2

    where:

        w = metadata similarity in [0, 1]
        D = Euclidean distance between normalized embeddings

    High weight:
        embeddings are pulled together.

    Low weight:
        embeddings are pushed apart toward the margin.

    Args:
        z1:
            First embeddings.
            Shape: [N, embedding_dim]

        z2:
            Second embeddings.
            Shape: [N, embedding_dim]

        weight:
            Metadata similarity weights.
            Shape: [N]

        margin:
            Contrastive margin.

    Returns:
        Scalar mean loss.
    """

    z1 = z1.float()
    z2 = z2.float()

    weight = weight.to(
        device=z1.device,
        dtype=torch.float32,
    )

    weight = torch.clamp(
        weight,
        min=0.0,
        max=1.0,
    )

    # Normalize embeddings.
    z1 = F.normalize(
        z1,
        p=2,
        dim=1,
    )

    z2 = F.normalize(
        z2,
        p=2,
        dim=1,
    )

    # Euclidean distance between normalized embeddings.
    distance = torch.linalg.vector_norm(
        z1 - z2,
        ord=2,
        dim=1,
    )

    # Similar pairs -> pull together.
    pull_loss = (
        weight
        * distance.pow(2)
    )

    # Dissimilar pairs -> push apart.
    push_distance = F.relu(
        margin - distance
    )

    push_loss = (
        (1.0 - weight)
        * push_distance.pow(2)
    )

    loss = 0.5 * (
        pull_loss
        + push_loss
    )

    return loss.mean()

def relative_displacement(
    lat1,
    lon1,
    lat2,
    lon2,
    azimuth1,
):
    """
    Convert two GPS positions into sideways and forward/backward
    displacement relative to the heading of image 1.

    Args:
        lat1, lon1:
            Position of reference image in degrees.

        lat2, lon2:
            Position of second image in degrees.

        azimuth1:
            Heading of reference image in degrees.
            0 = North
            90 = East
            180 = South
            270 = West

    Returns:
        sideways:
            Signed sideways displacement in metres.
            Positive = right
            Negative = left.

        forward:
            Signed forward/backward displacement in metres.
            Positive = forward
            Negative = backward.
    """

    # Earth radius in metres.
    earth_radius = 6371000.0

    # Convert degrees to radians.
    lat1_rad = torch.deg2rad(lat1)
    lat2_rad = torch.deg2rad(lat2)

    delta_lat = torch.deg2rad(lat2 - lat1)
    delta_lon = torch.deg2rad(lon2 - lon1)

    # Local North/East approximation.
    north = earth_radius * delta_lat

    mean_lat = 0.5 * (
        lat1_rad + lat2_rad
    )

    east = (
        earth_radius
        * torch.cos(mean_lat)
        * delta_lon
    )

    # Camera heading.
    heading = torch.deg2rad(azimuth1)

    # Project world displacement onto camera axes.
    forward = (
        north * torch.cos(heading)
        + east * torch.sin(heading)
    )

    sideways = (
        east * torch.cos(heading)
        - north * torch.sin(heading)
    )

    return sideways, forward

def metadata_similarity_from_gps(
    lat1,
    lon1,
    azimuth1,
    lat2,
    lon2,
    azimuth2,
):
    """
    Calculate similarity weight directly from image metadata.
    """

    sideways, forward = relative_displacement(
        lat1,
        lon1,
        lat2,
        lon2,
        azimuth1,
    )

    weight = metadata_similarity_weight(
        sideways_distance=sideways,
        forward_backward_distance=forward,
        azimuth1=azimuth1,
        azimuth2=azimuth2,
    )

    return weight