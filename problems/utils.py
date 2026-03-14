import os
import random
import numpy as np
import torch


def set_seed(seed=42):
    """Set random seeds across all RNGs so results are reproducible."""
    # Seed Python's built-in random number generator
    random.seed(seed)
    # Seed NumPy's random number generator
    np.random.seed(seed)
    # Seed PyTorch's CPU random number generator
    torch.manual_seed(seed)
    # If a CUDA GPU is available, also seed its RNG(s)
    if torch.cuda.is_available():
        # Seed the current GPU's RNG
        torch.cuda.manual_seed(seed)
        # Seed ALL GPUs' RNGs (useful for multi-GPU setups)
        torch.cuda.manual_seed_all(seed)


def get_device(use_cuda: bool = True) -> torch.device:
    """Get the appropriate device (GPU or CPU)."""
    if use_cuda:
        # First choice: NVIDIA CUDA GPU
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Second choice: Apple Metal Performance Shaders (Mac GPU)
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        # Fallback: no GPU found at all
        else:
            print("No compatible GPU found. Falling back to CPU.")
    # Default: CPU device
    return torch.device("cpu")


# Adapted from https://github.com/linkedin/Liger-Kernel/blob/main/test/utils.py
# @torch.no_grad() disables gradient tracking — we don't need gradients for correctness checking
@torch.no_grad()
def verbose_allclose(
        received: torch.Tensor,
        expected: torch.Tensor,
        rtol=1e-05,
        atol=1e-08,
        max_print=5
) -> list[str]:
    """
    Assert that two tensors are element-wise equal within a tolerance, providing detailed information about mismatches.

    Parameters:
    received (torch.Tensor): Tensor we actually got.
    expected (torch.Tensor): Tensor we expected to receive.
    rtol (float): Relative tolerance; relative to expected
    atol (float): Absolute tolerance.
    max_print (int): Maximum number of mismatched elements to print.

    Raises:
    AssertionError: If the tensors are not all close within the given tolerance.
    """
    # If shapes differ, there's no point comparing element-by-element
    if received.shape != expected.shape:
        return ["SIZE MISMATCH"]

    # Compute the absolute difference between each pair of elements: |received - expected|
    diff = torch.abs(received - expected)

    # Compute the allowed tolerance per element using the standard formula:
    # tolerance = atol + rtol * |expected|
    # Larger expected values get more slack (relative tolerance),
    # while small values are checked tightly (absolute tolerance).
    tolerance = atol + rtol * torch.abs(expected)

    # Check which elements exceed the allowed tolerance
    tol_mismatched = diff > tolerance

    # Check for NaN mismatches: one tensor has NaN where the other doesn't
    # (XOR: True only when exactly one side is NaN)
    nan_mismatched = torch.logical_xor(torch.isnan(received), torch.isnan(expected))

    # Check for positive infinity mismatches (one is +inf, the other isn't)
    posinf_mismatched = torch.logical_xor(torch.isposinf(received), torch.isposinf(expected))
    # Check for negative infinity mismatches (one is -inf, the other isn't)
    neginf_mismatched = torch.logical_xor(torch.isneginf(received), torch.isneginf(expected))

    # Combine all mismatch types with OR: an element is "mismatched" if it fails ANY check
    mismatched = torch.logical_or(
        torch.logical_or(tol_mismatched, nan_mismatched),
        torch.logical_or(posinf_mismatched, neginf_mismatched),
    )

    # Get the multi-dimensional indices (coordinates) of every mismatched element
    mismatched_indices = torch.nonzero(mismatched)

    # Count the total number of elements that failed the comparison
    num_mismatched = mismatched.count_nonzero().item()

    # If there are mismatches, build a human-readable error report
    if num_mismatched >= 1:
        mismatch_details = [f"Number of mismatched elements: {num_mismatched}"]

        # Print the first max_print mismatches showing index, received value, and expected value
        for index in mismatched_indices[:max_print]:
            i = tuple(index.tolist())
            mismatch_details.append(f"ERROR AT {i}: {received[i]} {expected[i]}")
        # If there are more mismatches than we printed, note how many are hidden
        if num_mismatched > max_print:
            mismatch_details.append(f"... and {num_mismatched - max_print} more mismatched elements.")
        return mismatch_details

    # Empty list means all elements matched within tolerance — success!
    return []


# @torch.no_grad() disables gradient tracking — not needed for equality checking
@torch.no_grad()
def verbose_allequal(received: torch.Tensor, expected: torch.Tensor, max_print: int=5):
    """
    Assert that two tensors are element-wise perfectly equal, providing detailed information about mismatches.

    Parameters:
    received (torch.Tensor): Tensor we actually got.
    expected (torch.Tensor): Tensor we expected to receive.
    max_print (int): Maximum number of mismatched elements to print.

    Returns:
         Empty string if tensors are equal, otherwise detailed error information
    """
    # Create a boolean mask: True wherever elements are NOT exactly equal (no tolerance allowed)
    mismatched = torch.not_equal(received, expected)
    # Get the multi-dimensional indices of all mismatched positions
    mismatched_indices = torch.nonzero(mismatched)

    # Count the total number of elements that don't match
    num_mismatched = mismatched.count_nonzero().item()

    # If there are any mismatches, build a detailed error report
    if num_mismatched >= 1:
        mismatch_details = [f"Number of mismatched elements: {num_mismatched}"]

        # Show the first max_print mismatches with index, received value, and expected value
        for index in mismatched_indices[:max_print]:
            i = tuple(index.tolist())
            mismatch_details.append(f"ERROR AT {i}: {received[i]} {expected[i]}")
        # Note how many additional mismatches were omitted from the output
        if num_mismatched > max_print:
            mismatch_details.append(f"... and {num_mismatched - max_print} more mismatched elements.")
        return mismatch_details

    # Empty list means every element is exactly equal — success!
    return []


def match_reference(data, output, reference: callable, rtol=1e-05, atol=1e-08) -> tuple[bool, str]:
    """
    Convenient "default" implementation for tasks' `check_implementation` function.
    Compares a submission's output against the reference (ground-truth) implementation's output.
    """
    # Run the reference implementation on the same input data to get the "correct" answer
    expected = reference(data)
    # Compare the submission output to the reference output within tolerance
    reasons = verbose_allclose(output, expected, rtol=rtol, atol=atol)

    # If there are any mismatch reasons, the submission failed correctness
    if len(reasons) > 0:
        return False, "mismatch found! custom implementation doesn't match reference: " + " ".join(reasons)

    # No mismatches — submission output is correct
    return True, ''


def make_match_reference(reference: callable, **kwargs):
    """
    Factory function: creates a check_implementation callable pre-configured with a
    specific reference function and tolerance settings (rtol, atol).
    This avoids repeating the reference and tolerance args in every problem definition.
    """
    def wrapped(data, output):
        return match_reference(data, output, reference=reference, **kwargs)
    return wrapped


class DeterministicContext:
    """
    Context manager that forces PyTorch to use deterministic (reproducible) algorithms.
    When you enter this context, nondeterministic GPU operations are disabled so that
    running the same code twice gives identical results. On exit, the original settings
    are restored.
    """
    def __init__(self):
        # These will store the original settings so we can restore them on exit
        self.allow_tf32 = None
        self.deterministic = None
        self.cublas = None

    def __enter__(self):
        # Save the current CUBLAS workspace config environment variable
        self.cublas = os.environ.get('CUBLAS_WORKSPACE_CONFIG', '')
        # Save whether TF32 (a lower-precision but faster float format) is currently allowed
        self.allow_tf32 = torch.backends.cudnn.allow_tf32
        # Save whether cuDNN is currently in deterministic mode
        self.deterministic = torch.backends.cudnn.deterministic
        # Disable TF32 — forces full FP32 precision for exact reproducibility
        torch.backends.cudnn.allow_tf32 = False
        # Force cuDNN to pick deterministic algorithms (may be slower but reproducible)
        torch.backends.cudnn.deterministic = True
        # Enable PyTorch-wide deterministic mode (will error on any nondeterministic op)
        torch.use_deterministic_algorithms(True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Restore all the original settings when leaving the context
        torch.backends.cudnn.allow_tf32 = self.allow_tf32
        torch.backends.cudnn.deterministic = self.deterministic
        torch.use_deterministic_algorithms(False)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = self.cublas

def clear_l2_cache():
    """
    Flush the GPU's L2 cache by allocating and writing a large dummy tensor.
    This ensures benchmark timing measurements aren't artificially fast
    due to data still sitting in the L2 cache from a previous kernel run.
    """
    # Allocate a large tensor on the GPU (32 * 1024 * 1024 int64s = 256 MB)
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
    # Write a value to every element — this forces the GPU to fill the L2 cache
    # with dummy data, evicting any previously cached kernel data
    dummy.fill_(42)
    # Free the GPU memory used by the dummy tensor
    del dummy
