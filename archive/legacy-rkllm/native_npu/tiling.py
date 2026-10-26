"""Recovered RKLLM 1.3.1 K-partition rule, independent of the official library.

Observed at librkllmc.so ELF VA 0xf74b0, called from the dynamic matmul
builder with K, a target-selected limit, K alignment and (A_layout == 2).
This module supplies boundaries only. It is not wired into the OpenNPU
backend and does not generate instructions or accumulate split products.
"""


def partition_k(k: int, limit: int, alignment: int = 32,
                equal_splits: bool = False) -> list[int]:
    """Return increasing K boundaries using the recovered rule.

Positive inputs in the compiler's signed 32-bit arithmetic domain are
accepted. Invalid cases raise ValueError instead of invoking native abort.
The target's limit/alignment must be supplied; hardware limits are not guessed.
"""
    if any(not isinstance(value, int) or isinstance(value, bool)
           for value in (k, limit, alignment)):
        raise TypeError("K, limit and alignment must be integers")
    if min(k, limit, alignment) <= 0:
        raise ValueError("K, limit and alignment must be positive")
    if max(k, limit, alignment) > 0x7fffffff or k + limit - 1 > 0x7fffffff:
        raise ValueError("Inputs exceed the recovered signed 32-bit arithmetic domain")
    if k <= limit:
        return [0, k]
    if not equal_splits:
        return list(range(0, k, limit)) + [k]
    if k % alignment or limit < alignment:
        raise ValueError("No equal aligned K partition fits the supplied limit")
    minimum_parts = (k + limit - 1) // limit
    for parts in range(minimum_parts, k // alignment + 1):
        if k % parts == 0:
            width = k // parts
            if width <= limit and width % alignment == 0:
                return [index * width for index in range(parts + 1)]
    raise ValueError("No equal aligned K partition fits the supplied limit")
