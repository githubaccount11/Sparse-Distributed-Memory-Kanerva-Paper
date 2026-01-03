"""
Sparse Distributed Memory (SDM) Implementation
Based on Pentti Kanerva's original work (1988)

SDM is a mathematical model of human long-term memory that uses high-dimensional
binary vectors and sparse addressing to achieve robust associative memory capabilities.
"""

import numpy as np
from typing import Optional, Tuple, List


class SparseDistributedMemory:
    """
    Sparse Distributed Memory implementation following Kanerva's original design.
    
    The memory consists of:
    - Address space: N-dimensional binary vectors (hard locations)
    - Data counters: Integer counters for each bit position at each address
    - Access radius: Hamming distance threshold for selecting active locations
    
    Key properties:
    - Content-addressable (associative) memory
    - Robust to noise and partial matches
    - Prototype formation from similar patterns
    - Sequential/temporal storage capability
    """
    
    def __init__(
        self,
        address_length: int = 256,
        word_length: int = 256,
        num_hard_locations: int = 1000,
        access_radius: Optional[int] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize the Sparse Distributed Memory.
        
        Args:
            address_length: Number of bits in address vectors (n)
            word_length: Number of bits in data words (m)
            num_hard_locations: Number of physical memory locations (H)
            access_radius: Hamming distance threshold for activation
            seed: Random seed for reproducibility
        """
        self.address_length = address_length
        self.word_length = word_length
        self.num_hard_locations = num_hard_locations
        
        # Default access radius - set to activate ~5-10% of hard locations
        # For n-bit random vectors, expected Hamming distance is n/2 with std dev sqrt(n)/2
        # For n=256: mean=128, std=8. We want radius close to mean to get activations.
        if access_radius is None:
            # Radius = n/2 - 1 std dev = 128 - 8 = 120 for n=256
            # This activates locations within 1 std dev of mean, ~16% of locations
            self.access_radius = int(address_length / 2 - np.sqrt(address_length) / 2)
        else:
            self.access_radius = access_radius
        
        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize hard locations (random binary addresses)
        self.hard_locations = np.random.randint(0, 2, size=(num_hard_locations, address_length), dtype=np.int8)
        
        # Initialize data counters
        self.counters = np.zeros((num_hard_locations, word_length), dtype=np.int32)
        
        # Statistics tracking
        self.write_count = 0
        self.read_count = 0
    
    def hamming_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> int:
        """Calculate Hamming distance between two binary vectors."""
        return np.sum(vec1 != vec2)
    
    def get_activated_locations(self, address: np.ndarray) -> np.ndarray:
        """Find all hard locations within the access radius of the given address."""
        distances = np.sum(self.hard_locations != address, axis=1)
        activated = distances <= self.access_radius
        return activated
    
    def write(self, address: np.ndarray, data: np.ndarray) -> int:
        """
        Write data to memory at the given address.
        
        Args:
            address: Binary address vector (length = address_length)
            data: Binary data vector (length = word_length)
            
        Returns:
            Number of activated locations
        """
        address = np.asarray(address, dtype=np.int8)
        data = np.asarray(data, dtype=np.int8)
        
        activated = self.get_activated_locations(address)
        num_activated = np.sum(activated)
        
        if num_activated == 0:
            return 0
        
        # Convert data to +1/-1 format
        data_signed = 2 * data - 1
        
        # Update counters at all activated locations
        self.counters[activated] += data_signed
        self.write_count += 1
        
        return num_activated
    
    def read(self, address: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Read data from memory at the given address.
        
        Args:
            address: Binary address vector (length = address_length)
            
        Returns:
            Tuple of (reconstructed binary data vector, number of activated locations)
        """
        address = np.asarray(address, dtype=np.int8)
        
        activated = self.get_activated_locations(address)
        num_activated = np.sum(activated)
        
        if num_activated == 0:
            return np.zeros(self.word_length, dtype=np.int8), 0
        
        # Sum counters from all activated locations
        summed_counters = np.sum(self.counters[activated], axis=0)
        
        # Threshold to get binary output
        output = (summed_counters > 0).astype(np.int8)
        self.read_count += 1
        
        return output, num_activated
    
    def iterative_read(
        self,
        address: np.ndarray,
        max_iterations: int = 10,
        convergence_threshold: int = 0
    ) -> Tuple[np.ndarray, int, bool]:
        """Perform iterative reading (pattern completion/cleanup)."""
        current = np.asarray(address, dtype=np.int8)
        
        for i in range(max_iterations):
            output, _ = self.read(current)
            distance = self.hamming_distance(current, output)
            if distance <= convergence_threshold:
                return output, i + 1, True
            current = output
        
        return current, max_iterations, False
    
    def reset(self):
        """Reset all counters to zero."""
        self.counters.fill(0)
        self.write_count = 0
        self.read_count = 0
    
    def get_statistics(self) -> dict:
        """Get memory statistics."""
        non_zero_counters = np.sum(self.counters != 0)
        total_counters = self.counters.size
        
        return {
            'address_length': self.address_length,
            'word_length': self.word_length,
            'num_hard_locations': self.num_hard_locations,
            'access_radius': self.access_radius,
            'write_count': self.write_count,
            'read_count': self.read_count,
            'non_zero_counters': non_zero_counters,
            'counter_utilization': non_zero_counters / total_counters,
            'counter_range': (self.counters.min(), self.counters.max())
        }


def create_random_binary_vector(length: int, ones_probability: float = 0.5) -> np.ndarray:
    """Create a random binary vector with specified probability of 1s."""
    return (np.random.random(length) < ones_probability).astype(np.int8)


def add_noise_to_vector(vector: np.ndarray, noise_probability: float) -> np.ndarray:
    """Add random bit flips to a binary vector."""
    noise_mask = np.random.random(len(vector)) < noise_probability
    noisy_vector = vector.copy()
    noisy_vector[noise_mask] = 1 - noisy_vector[noise_mask]
    return noisy_vector
