"""Converter for a hardware image offset held as an (x, y) leaf in mas."""

from hwoutils.leaves import as_float_leaf


def as_offset_mas_leaf(value):
    """Convert an (x, y) image offset in milliarcseconds to a leaf, keeping None.

    Args:
        value: None, or two numbers (x, y) in mas along the detector axes.

    Returns:
        None, or a floating JAX array of shape (2,).

    Raises:
        ValueError: If the value does not have shape (2,).
    """
    if value is None:
        return None
    leaf = as_float_leaf(value)
    if leaf.shape != (2,):
        raise ValueError("an image offset must have shape (2,): (x, y) in mas")
    return leaf
