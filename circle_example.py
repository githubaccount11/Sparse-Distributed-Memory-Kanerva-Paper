#!/usr/bin/env python3
"""
Circle Prototype Construction Example
=====================================

This example demonstrates Kanerva's classic circle prototype construction,
showing how SDM can form an ideal prototype pattern from multiple noisy examples.

Reference: Kanerva, P. (1988). Sparse Distributed Memory. MIT Press.

Run with: python circle_example.py
"""

import numpy as np
from sdm_core import SparseDistributedMemory, add_noise_to_vector


def create_circle_bitmap(size: int = 16, radius: float = None) -> np.ndarray:
    """Create a binary bitmap of a circle."""
    if radius is None:
        radius = size / 2 - 2
        
    bitmap = np.zeros((size, size), dtype=np.int8)
    center = size / 2 - 0.5
    
    for y in range(size):
        for x in range(size):
            distance = np.sqrt((x - center) ** 2 + (y - center) ** 2)
            if abs(distance - radius) <= 1.0:
                bitmap[y, x] = 1
    
    return bitmap


def create_square_bitmap(size: int = 16, side: int = None) -> np.ndarray:
    """Create a binary bitmap of a square outline."""
    if side is None:
        side = size - 4
        
    bitmap = np.zeros((size, size), dtype=np.int8)
    start = (size - side) // 2
    end = start + side
    
    bitmap[start, start:end] = 1
    bitmap[end-1, start:end] = 1
    bitmap[start:end, start] = 1
    bitmap[start:end, end-1] = 1
    
    return bitmap


def bitmap_to_vector(bitmap: np.ndarray) -> np.ndarray:
    """Flatten a 2D bitmap into a 1D binary vector."""
    return bitmap.flatten().astype(np.int8)


def vector_to_bitmap(vector: np.ndarray, size: int) -> np.ndarray:
    """Reshape a 1D vector back into a 2D bitmap."""
    return vector.reshape(size, size)


def display_bitmap(bitmap: np.ndarray, title: str = None, chars: str = ' #'):
    """Display a bitmap as ASCII art."""
    if title:
        print(f"\n{title}")
        print("=" * len(title))
    
    for row in bitmap:
        print(''.join(chars[int(b)] for b in row))


def display_bitmap_comparison(bitmaps: list, titles: list, chars: str = ' #'):
    """Display multiple bitmaps side by side."""
    size = bitmaps[0].shape[0]
    
    print()
    for title in titles:
        print(f"{title:^{size+2}}", end="  ")
    print()
    
    for _ in titles:
        print("-" * (size + 2), end="  ")
    print()
    
    for row_idx in range(size):
        for bitmap in bitmaps:
            row_str = ''.join(chars[int(b)] for b in bitmap[row_idx])
            print(f" {row_str} ", end="  ")
        print()


def calculate_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate similarity (1 - normalized Hamming distance)."""
    hamming_distance = np.sum(vec1 != vec2)
    return 1.0 - (hamming_distance / len(vec1))


def run_circle_prototype_demo():
    """Demonstrate prototype construction using the circle example."""
    print("=" * 70)
    print("SPARSE DISTRIBUTED MEMORY - Circle Prototype Construction")
    print("Based on Kanerva's original work (1988)")
    print("=" * 70)
    
    # Parameters
    BITMAP_SIZE = 16
    VECTOR_LENGTH = BITMAP_SIZE * BITMAP_SIZE  # 256 bits
    NUM_NOISY_EXAMPLES = 50
    NOISE_PROBABILITY = 0.15
    
    print(f"\nParameters:")
    print(f"  Bitmap size: {BITMAP_SIZE}x{BITMAP_SIZE} = {VECTOR_LENGTH} bits")
    print(f"  Number of noisy examples: {NUM_NOISY_EXAMPLES}")
    print(f"  Noise probability: {NOISE_PROBABILITY * 100}%")
    
    # Create the ideal circle
    ideal_circle = create_circle_bitmap(BITMAP_SIZE)
    ideal_vector = bitmap_to_vector(ideal_circle)
    
    print(f"\n1. IDEAL CIRCLE (our target prototype):")
    display_bitmap(ideal_circle)
    
    # Create SDM
    # Use access_radius=120 to activate ~5-10% of the 1000 hard locations
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=1000,
        access_radius=120,  # Explicit radius for reliable activation
        seed=42
    )
    
    print(f"\n2. SDM Configuration:")
    stats = sdm.get_statistics()
    print(f"  Address/Word length: {stats['address_length']} bits")
    print(f"  Hard locations: {stats['num_hard_locations']}")
    print(f"  Access radius: {stats['access_radius']}")
    
    # Store noisy examples
    print(f"\n3. STORING {NUM_NOISY_EXAMPLES} NOISY EXAMPLES...")
    
    reference_address = ideal_vector.copy()
    noisy_examples = []
    total_activated = 0
    
    for i in range(NUM_NOISY_EXAMPLES):
        noisy_circle = add_noise_to_vector(ideal_vector, NOISE_PROBABILITY)
        noisy_examples.append(noisy_circle)
        activated = sdm.write(reference_address, noisy_circle)
        total_activated += activated
    
    avg_activated = total_activated / NUM_NOISY_EXAMPLES
    print(f"  Average activated locations per write: {avg_activated:.1f}")
    
    # Show sample noisy examples
    print(f"\n4. SAMPLE NOISY EXAMPLES (showing 3 of {NUM_NOISY_EXAMPLES}):")
    sample_indices = [0, NUM_NOISY_EXAMPLES // 2, NUM_NOISY_EXAMPLES - 1]
    sample_bitmaps = [vector_to_bitmap(noisy_examples[i], BITMAP_SIZE) for i in sample_indices]
    sample_titles = [f"Example {i+1}" for i in sample_indices]
    display_bitmap_comparison(sample_bitmaps, sample_titles)
    
    similarities = [calculate_similarity(ideal_vector, ex) for ex in noisy_examples]
    avg_similarity = np.mean(similarities)
    print(f"\n  Average similarity of noisy examples to ideal: {avg_similarity*100:.1f}%")
    
    # Read back the prototype
    print("\n5. READING BACK THE PROTOTYPE...")
    retrieved_vector, num_activated = sdm.read(reference_address)
    retrieved_bitmap = vector_to_bitmap(retrieved_vector, BITMAP_SIZE)
    
    print(f"  Activated locations for read: {num_activated}")
    
    # Compare results
    print("\n6. COMPARISON - Ideal vs Retrieved Prototype:")
    display_bitmap_comparison(
        [ideal_circle, retrieved_bitmap],
        ["Ideal Circle", "Retrieved Prototype"]
    )
    
    # Calculate accuracy
    similarity_to_ideal = calculate_similarity(ideal_vector, retrieved_vector)
    print(f"\n7. RESULTS:")
    print(f"  Similarity of retrieved prototype to ideal: {similarity_to_ideal*100:.1f}%")
    print(f"  Bits matching: {int(similarity_to_ideal * VECTOR_LENGTH)}/{VECTOR_LENGTH}")
    
    # Show difference
    difference = (ideal_vector != retrieved_vector).astype(np.int8)
    num_different = np.sum(difference)
    
    if num_different > 0:
        print(f"\n  Difference map ({num_different} bits differ):")
        diff_bitmap = vector_to_bitmap(difference, BITMAP_SIZE)
        display_bitmap(diff_bitmap, chars=' x')
    else:
        print("\n  PERFECT MATCH! The prototype was recovered exactly.")
    
    # Demonstrate noise cleanup
    print("\n8. NOISE CLEANUP DEMONSTRATION:")
    print("   Using iterative read to clean up a very noisy input...")
    
    very_noisy = add_noise_to_vector(ideal_vector, 0.30)
    noisy_bitmap = vector_to_bitmap(very_noisy, BITMAP_SIZE)
    
    initial_sim = calculate_similarity(ideal_vector, very_noisy)
    print(f"   Initial similarity to ideal: {initial_sim*100:.1f}%")
    
    cleaned_vector, iterations, converged = sdm.iterative_read(very_noisy, max_iterations=5)
    cleaned_bitmap = vector_to_bitmap(cleaned_vector, BITMAP_SIZE)
    
    final_sim = calculate_similarity(ideal_vector, cleaned_vector)
    print(f"   After {iterations} iterations: {final_sim*100:.1f}% similarity")
    print(f"   Converged: {converged}")
    
    display_bitmap_comparison(
        [noisy_bitmap, cleaned_bitmap, ideal_circle],
        ["Very Noisy Input", "After Cleanup", "Ideal"]
    )
    
    # Memory statistics
    print("\n9. MEMORY STATISTICS:")
    stats = sdm.get_statistics()
    print(f"  Total writes: {stats['write_count']}")
    print(f"  Total reads: {stats['read_count']}")
    print(f"  Counter utilization: {stats['counter_utilization']*100:.1f}%")
    print(f"  Counter range: {stats['counter_range']}")
    
    print("\n" + "=" * 70)
    print("CIRCLE PROTOTYPE DEMONSTRATION COMPLETE")
    print("=" * 70)
    print("""
KEY INSIGHTS:

1. PROTOTYPE FORMATION: SDM naturally extracts the common pattern from
   multiple noisy examples. Consistent bits accumulate while noise cancels.

2. NOISE TOLERANCE: Even with significant noise in each example, the
   underlying pattern is recovered because the shared structure dominates.

3. CONTENT-ADDRESSABLE: We retrieve the prototype by querying with a
   similar pattern - the memory is addressed by content, not location.

4. CLEANUP: The iterative read process can clean up noisy inputs by
   repeatedly matching and reconstructing, converging toward stored patterns.
""")


def run_shape_discrimination_demo():
    """Extended demo: Distinguish between circle and square prototypes."""
    print("\n" + "=" * 70)
    print("BONUS: Multiple Prototype Discrimination")
    print("=" * 70)
    
    BITMAP_SIZE = 16
    VECTOR_LENGTH = BITMAP_SIZE * BITMAP_SIZE
    NUM_EXAMPLES = 30
    NOISE_PROB = 0.10
    
    circle = create_circle_bitmap(BITMAP_SIZE)
    circle_vec = bitmap_to_vector(circle)
    
    square = create_square_bitmap(BITMAP_SIZE)
    square_vec = bitmap_to_vector(square)
    
    print("\nIdeal Prototypes:")
    display_bitmap_comparison([circle, square], ["Circle", "Square"])
    
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=1000,
        access_radius=120,
        seed=42
    )
    
    print(f"\nStoring {NUM_EXAMPLES} noisy circles...")
    for _ in range(NUM_EXAMPLES):
        noisy = add_noise_to_vector(circle_vec, NOISE_PROB)
        sdm.write(circle_vec, noisy)
    
    print(f"Storing {NUM_EXAMPLES} noisy squares...")
    for _ in range(NUM_EXAMPLES):
        noisy = add_noise_to_vector(square_vec, NOISE_PROB)
        sdm.write(square_vec, noisy)
    
    retrieved_circle, _ = sdm.read(circle_vec)
    retrieved_square, _ = sdm.read(square_vec)
    
    print("\nRetrieved Prototypes:")
    display_bitmap_comparison(
        [vector_to_bitmap(retrieved_circle, BITMAP_SIZE),
         vector_to_bitmap(retrieved_square, BITMAP_SIZE)],
        ["Retrieved Circle", "Retrieved Square"]
    )
    
    print("\nTesting with a noisy circle (25% noise):")
    test_input = add_noise_to_vector(circle_vec, 0.25)
    display_bitmap(vector_to_bitmap(test_input, BITMAP_SIZE), "Test Input")
    
    retrieved, _ = sdm.read(test_input)
    
    sim_to_circle = calculate_similarity(retrieved, circle_vec)
    sim_to_square = calculate_similarity(retrieved, square_vec)
    
    print(f"\nRetrieval similarities:")
    print(f"  To circle prototype: {sim_to_circle*100:.1f}%")
    print(f"  To square prototype: {sim_to_square*100:.1f}%")
    print(f"  Classification: {'CIRCLE' if sim_to_circle > sim_to_square else 'SQUARE'}")


if __name__ == "__main__":
    run_circle_prototype_demo()
    run_shape_discrimination_demo()
