"""Experimental denomination estimates based on calibrated pixel radii."""

from collections.abc import Mapping, Sequence


COIN_DENOMINATIONS = (100, 200, 500, 1000)


def validate_radius_references(
    reference_radii_by_denomination: Mapping[int, float],
) -> None:
    """Validate one positive pixel-radius reference for each supported value."""
    if set(reference_radii_by_denomination) != set(COIN_DENOMINATIONS):
        raise ValueError(
            "Kalibrasi harus berisi tepat nominal Rp100, Rp200, Rp500, dan Rp1.000."
        )
    radii = tuple(reference_radii_by_denomination.values())
    if any(radius <= 0 for radius in radii):
        raise ValueError("Semua radius acuan harus lebih besar dari 0.")
    if len(set(radii)) != len(radii):
        raise ValueError("Setiap nominal harus memiliki radius acuan yang berbeda.")


def classify_coin_radii(
    detected_radii: Sequence[int],
    reference_radii_by_denomination: Mapping[int, float],
    max_relative_error: float = 0.25,
) -> tuple[int | None, ...]:
    """Estimate denomination by nearest calibrated radius; None means unknown."""
    validate_radius_references(reference_radii_by_denomination)
    if not 0 < max_relative_error < 1:
        raise ValueError("Toleransi relatif harus lebih besar dari 0 dan kurang dari 1.")

    predictions: list[int | None] = []
    for detected_radius in detected_radii:
        if detected_radius <= 0:
            raise ValueError("Radius hasil deteksi harus lebih besar dari 0.")
        denomination = min(
            COIN_DENOMINATIONS,
            key=lambda value: abs(
                detected_radius - reference_radii_by_denomination[value]
            )
            / reference_radii_by_denomination[value],
        )
        reference_radius = reference_radii_by_denomination[denomination]
        relative_error = abs(detected_radius - reference_radius) / reference_radius
        predictions.append(
            denomination if relative_error <= max_relative_error else None
        )

    return tuple(predictions)


def summarize_predictions(
    predictions: Sequence[int | None],
) -> tuple[dict[int, int], int, int]:
    """Return denomination counts, estimated total, and number of unknown coins."""
    counts = {denomination: 0 for denomination in COIN_DENOMINATIONS}
    unknown_count = 0
    for prediction in predictions:
        if prediction is None:
            unknown_count += 1
        elif prediction in counts:
            counts[prediction] += 1
        else:
            raise ValueError(f"Nominal tidak didukung: {prediction}")

    estimated_total = sum(
        denomination * count for denomination, count in counts.items()
    )
    return counts, estimated_total, unknown_count


def format_rupiah(amount: int) -> str:
    """Format an integer amount using Indonesian thousands separators."""
    return f"Rp{amount:,}".replace(",", ".")
