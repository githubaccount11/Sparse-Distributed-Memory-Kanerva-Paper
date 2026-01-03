#!/usr/bin/env python3
"""
Roman Numerals Sequence Recall Example
======================================

This example demonstrates Kanerva's Roman Numerals sequence memory,
showing how SDM can store and recall ordered sequences.

Reference: Kanerva, P. (1988). Sparse Distributed Memory. MIT Press.

Run with: python roman_example.py
"""

import numpy as np
from sdm_core import SparseDistributedMemory, create_random_binary_vector, add_noise_to_vector


class SymbolEncoder:
    """Encodes symbols as random binary vectors."""
    
    def __init__(self, vector_length: int = 256, seed: int = None):
        self.vector_length = vector_length
        self.symbol_to_vector = {}
        
        if seed is not None:
            np.random.seed(seed)
    
    def encode(self, symbol: str) -> np.ndarray:
        """Get or create a binary vector for a symbol."""
        if symbol not in self.symbol_to_vector:
            vector = create_random_binary_vector(self.vector_length)
            self.symbol_to_vector[symbol] = vector
        return self.symbol_to_vector[symbol].copy()
    
    def decode(self, vector: np.ndarray) -> str:
        """Find the closest matching symbol for a vector."""
        if len(self.symbol_to_vector) == 0:
            return "<?>"
        
        best_symbol = None
        best_distance = float('inf')
        
        for symbol, stored_vector in self.symbol_to_vector.items():
            distance = np.sum(vector != stored_vector)
            if distance < best_distance:
                best_distance = distance
                best_symbol = symbol
        
        return best_symbol
    
    def decode_with_confidence(self, vector: np.ndarray) -> tuple:
        """Decode a vector and return confidence information."""
        if len(self.symbol_to_vector) == 0:
            return "<??>", 0.0, "<??>", 0.0
        
        distances = []
        for symbol, stored_vector in self.symbol_to_vector.items():
            distance = np.sum(vector != stored_vector)
            similarity = 1.0 - (distance / self.vector_length)
            distances.append((symbol, similarity))
        
        distances.sort(key=lambda x: x[1], reverse=True)
        
        if len(distances) >= 2:
            return distances[0][0], distances[0][1], distances[1][0], distances[1][1]
        else:
            return distances[0][0], distances[0][1], None, 0.0


def print_separator(char: str = "=", width: int = 70):
    """Print a separator line."""
    print(char * width)


def run_roman_numerals_demo():
    """Demonstrate sequence storage and recall using Roman numerals I-X."""
    print_separator()
    print("SPARSE DISTRIBUTED MEMORY - Roman Numerals Sequence Recall")
    print("Based on Kanerva's original work (1988)")
    print_separator()
    
    ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    VECTOR_LENGTH = 256
    
    print(f"\nSequence to store: {' -> '.join(ROMAN_NUMERALS)}")
    print(f"Vector length: {VECTOR_LENGTH} bits")
    
    encoder = SymbolEncoder(vector_length=VECTOR_LENGTH, seed=42)
    
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=1000,
        access_radius=120,
        seed=42
    )
    
    # Pre-encode all symbols
    print("\n1. ENCODING SYMBOLS:")
    print("-" * 40)
    for numeral in ROMAN_NUMERALS:
        vec = encoder.encode(numeral)
        ones_count = np.sum(vec)
        print(f"   {numeral:>4} -> [{ones_count} ones, {VECTOR_LENGTH - ones_count} zeros]")
    
    end_marker = encoder.encode("END")
    
    # Store the sequence
    print("\n2. STORING SEQUENCE LINKS:")
    print("-" * 40)
    
    for i in range(len(ROMAN_NUMERALS)):
        current = encoder.encode(ROMAN_NUMERALS[i])
        
        if i < len(ROMAN_NUMERALS) - 1:
            next_item = encoder.encode(ROMAN_NUMERALS[i + 1])
            next_name = ROMAN_NUMERALS[i + 1]
        else:
            next_item = end_marker
            next_name = "END"
        
        activated = sdm.write(current, next_item)
        print(f"   {ROMAN_NUMERALS[i]:>4} -> {next_name:<4} (activated {activated} locations)")
    
    # Test forward recall
    print("\n3. FORWARD SEQUENCE RECALL:")
    print("-" * 40)
    print("   Starting from 'I' and following the chain...\n")
    
    current_symbol = "I"
    recalled_sequence = [current_symbol]
    max_steps = 15
    
    print(f"   Step 0: {current_symbol}", end="")
    
    for step in range(1, max_steps):
        address = encoder.encode(current_symbol)
        retrieved_vector, num_activated = sdm.read(address)
        next_symbol, confidence, _, _ = encoder.decode_with_confidence(retrieved_vector)
        
        print(f" -> Step {step}: {next_symbol} ({confidence*100:.0f}%)", end="")
        
        if next_symbol == "END":
            print(" [END]")
            break
        
        recalled_sequence.append(next_symbol)
        current_symbol = next_symbol
    
    print(f"\n   Recalled sequence: {' -> '.join(recalled_sequence)}")
    print(f"   Expected sequence: {' -> '.join(ROMAN_NUMERALS)}")
    
    correct = sum(1 for r, e in zip(recalled_sequence, ROMAN_NUMERALS) if r == e)
    print(f"   Accuracy: {correct}/{len(ROMAN_NUMERALS)} ({100*correct/len(ROMAN_NUMERALS):.0f}%)")
    
    # Test starting from middle
    print("\n4. SEQUENCE CONTINUATION (Starting from middle):")
    print("-" * 40)
    
    for start_symbol in ["IV", "VII"]:
        print(f"\n   Starting from '{start_symbol}'...")
        
        current_symbol = start_symbol
        recalled_sequence = [current_symbol]
        
        for step in range(max_steps):
            address = encoder.encode(current_symbol)
            retrieved_vector, _ = sdm.read(address)
            next_symbol = encoder.decode(retrieved_vector)
            
            if next_symbol == "END":
                break
            
            recalled_sequence.append(next_symbol)
            current_symbol = next_symbol
        
        print(f"   Recalled: {' -> '.join(recalled_sequence)}")
    
    # Test with noise
    print("\n5. NOISY INPUT RECOVERY:")
    print("-" * 40)
    
    for noise_level in [0.1, 0.2, 0.3]:
        test_symbol = "V"
        clean_vector = encoder.encode(test_symbol)
        noisy_vector = add_noise_to_vector(clean_vector, noise_level)
        
        retrieved_vector, num_activated = sdm.read(noisy_vector)
        decoded, confidence, second, second_conf = encoder.decode_with_confidence(retrieved_vector)
        
        print(f"\n   Noisy '{test_symbol}' ({noise_level*100:.0f}% noise):")
        print(f"     Retrieved -> {decoded} ({confidence*100:.0f}% confidence)")
        print(f"     Second best: {second} ({second_conf*100:.0f}%)")
    
    # Statistics
    print("\n6. MEMORY STATISTICS:")
    print("-" * 40)
    stats = sdm.get_statistics()
    print(f"   Writes: {stats['write_count']}")
    print(f"   Reads: {stats['read_count']}")
    print(f"   Counter utilization: {stats['counter_utilization']*100:.1f}%")
    
    print_separator()
    print("FORWARD SEQUENCE DEMO COMPLETE")
    print_separator()


def run_bidirectional_sequence_demo():
    """Demonstrate bidirectional sequence storage and recall."""
    print("\n")
    print_separator()
    print("BIDIRECTIONAL SEQUENCE RECALL")
    print_separator()
    
    ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    VECTOR_LENGTH = 256
    
    encoder = SymbolEncoder(vector_length=VECTOR_LENGTH, seed=123)
    
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=1000,
        access_radius=120,
        seed=123
    )
    
    # Pre-encode all symbols
    for numeral in ROMAN_NUMERALS:
        encoder.encode(numeral)
    encoder.encode("START")
    encoder.encode("END")
    
    print("\n1. STORING BIDIRECTIONAL LINKS:")
    print("-" * 40)
    
    # Store forward links
    print("   Forward links:")
    for i in range(len(ROMAN_NUMERALS)):
        current = encoder.encode(ROMAN_NUMERALS[i])
        if i < len(ROMAN_NUMERALS) - 1:
            next_vec = encoder.encode(ROMAN_NUMERALS[i + 1])
        else:
            next_vec = encoder.encode("END")
        sdm.write(current, next_vec)
        print(f"     {ROMAN_NUMERALS[i]} -> {ROMAN_NUMERALS[i+1] if i < len(ROMAN_NUMERALS)-1 else 'END'}")
    
    # Direction vector for backward links
    np.random.seed(999)
    direction_vector = create_random_binary_vector(VECTOR_LENGTH)
    
    print("\n   Backward links (using direction marker):")
    for i in range(len(ROMAN_NUMERALS) - 1, 0, -1):
        current = encoder.encode(ROMAN_NUMERALS[i])
        reverse_address = (current + direction_vector) % 2
        prev_vec = encoder.encode(ROMAN_NUMERALS[i - 1])
        sdm.write(reverse_address.astype(np.int8), prev_vec)
        print(f"     {ROMAN_NUMERALS[i]} <- {ROMAN_NUMERALS[i-1]}")
    
    first = encoder.encode(ROMAN_NUMERALS[0])
    reverse_address = (first + direction_vector) % 2
    start_vec = encoder.encode("START")
    sdm.write(reverse_address.astype(np.int8), start_vec)
    
    # Test forward recall
    print("\n2. FORWARD RECALL (V -> X):")
    print("-" * 40)
    
    current_symbol = "V"
    sequence = [current_symbol]
    
    for _ in range(10):
        address = encoder.encode(current_symbol)
        retrieved, _ = sdm.read(address)
        next_symbol = encoder.decode(retrieved)
        
        if next_symbol == "END":
            break
        
        sequence.append(next_symbol)
        current_symbol = next_symbol
    
    print(f"   {' -> '.join(sequence)} -> END")
    
    # Test backward recall
    print("\n3. BACKWARD RECALL (V -> I):")
    print("-" * 40)
    
    current_symbol = "V"
    sequence = [current_symbol]
    
    for _ in range(10):
        address = encoder.encode(current_symbol)
        reverse_address = (address + direction_vector) % 2
        retrieved, _ = sdm.read(reverse_address.astype(np.int8))
        prev_symbol = encoder.decode(retrieved)
        
        if prev_symbol == "START":
            break
        
        sequence.append(prev_symbol)
        current_symbol = prev_symbol
    
    print(f"   {' <- '.join(sequence)} <- START")
    
    print_separator()
    print("BIDIRECTIONAL DEMO COMPLETE")
    print_separator()


def run_multiple_sequences_demo():
    """Demonstrate storing multiple overlapping sequences."""
    print("\n")
    print_separator()
    print("MULTIPLE SEQUENCES DEMO")
    print_separator()
    
    VECTOR_LENGTH = 256
    
    sequences = {
        "Count": ["one", "two", "three", "four", "five"],
        "Week": ["Mon", "Tue", "Wed", "Thu", "Fri"],
        "Alphabet": ["A", "B", "C", "D", "E"]
    }
    
    encoder = SymbolEncoder(vector_length=VECTOR_LENGTH, seed=555)
    
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=2000,
        access_radius=120,
        seed=555
    )
    
    # Pre-encode all symbols
    all_symbols = set()
    for seq in sequences.values():
        all_symbols.update(seq)
    all_symbols.add("END")
    
    for symbol in all_symbols:
        encoder.encode(symbol)
    
    print("\n1. STORING MULTIPLE SEQUENCES:")
    print("-" * 40)
    
    REPETITIONS = 3
    
    for name, seq in sequences.items():
        print(f"\n   {name}: {' -> '.join(seq)}")
        
        for rep in range(REPETITIONS):
            for i in range(len(seq)):
                current = encoder.encode(seq[i])
                if i < len(seq) - 1:
                    next_vec = encoder.encode(seq[i + 1])
                else:
                    next_vec = encoder.encode("END")
                sdm.write(current, next_vec)
    
    # Recall each sequence
    print("\n2. RECALLING SEQUENCES:")
    print("-" * 40)
    
    for name, seq in sequences.items():
        start = seq[0]
        current_symbol = start
        recalled = [current_symbol]
        
        for _ in range(10):
            address = encoder.encode(current_symbol)
            retrieved, activated = sdm.read(address)
            next_symbol, confidence, _, _ = encoder.decode_with_confidence(retrieved)
            
            if next_symbol == "END" or next_symbol in recalled:
                break
            
            recalled.append(next_symbol)
            current_symbol = next_symbol
        
        original = ' -> '.join(seq)
        result = ' -> '.join(recalled)
        match = "[OK]" if recalled == seq else "[MISS]"
        
        print(f"\n   {name}:")
        print(f"     Original: {original}")
        print(f"     Recalled: {result} {match}")
    
    print("\n")
    print_separator()
    print("MULTIPLE SEQUENCES DEMO COMPLETE")
    print_separator()


def run_sequence_completion_demo():
    """Demonstrate how SDM can complete partially known sequences."""
    print("\n")
    print_separator()
    print("SEQUENCE COMPLETION DEMO")
    print_separator()
    
    ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    VECTOR_LENGTH = 256
    
    encoder = SymbolEncoder(vector_length=VECTOR_LENGTH, seed=777)
    
    sdm = SparseDistributedMemory(
        address_length=VECTOR_LENGTH,
        word_length=VECTOR_LENGTH,
        num_hard_locations=1000,
        access_radius=120,
        seed=777
    )
    
    for numeral in ROMAN_NUMERALS:
        encoder.encode(numeral)
    encoder.encode("END")
    
    for i in range(len(ROMAN_NUMERALS)):
        current = encoder.encode(ROMAN_NUMERALS[i])
        if i < len(ROMAN_NUMERALS) - 1:
            next_vec = encoder.encode(ROMAN_NUMERALS[i + 1])
        else:
            next_vec = encoder.encode("END")
        sdm.write(current, next_vec)
    
    print("\nStored sequence: I -> II -> III -> IV -> V -> VI -> VII -> VIII -> IX -> X")
    
    print("\nSEQUENCE COMPLETION TESTS:")
    print("-" * 40)
    
    test_starts = ["III", "VI", "IX"]
    
    for start in test_starts:
        print(f"\n   Starting from '{start}':")
        
        current = start
        sequence = [current]
        
        for _ in range(15):
            address = encoder.encode(current)
            retrieved, _ = sdm.read(address)
            next_symbol = encoder.decode(retrieved)
            
            if next_symbol == "END":
                break
            
            sequence.append(next_symbol)
            current = next_symbol
        
        print(f"   Completed: {' -> '.join(sequence)} -> END")
        
        start_idx = ROMAN_NUMERALS.index(start)
        expected = ROMAN_NUMERALS[start_idx:]
        print(f"   Expected:  {' -> '.join(expected)} -> END")
    
    print("\n")
    print_separator()
    print("SEQUENCE COMPLETION DEMO COMPLETE")
    print_separator()
    print("""
KEY INSIGHTS FROM SEQUENCE DEMONSTRATIONS:

1. TEMPORAL ASSOCIATION: SDM stores sequences by linking each item to its
   successor. The address points to the current state, the data contains
   the next state.

2. SEQUENCE COMPLETION: Starting from any point, SDM can recall the rest
   of the sequence by following the chain of associations.

3. BIDIRECTIONAL STORAGE: By using separate "address spaces" (via XOR with
   a direction vector), SDM can store and recall sequences in both directions.

4. MULTIPLE SEQUENCES: SDM can store multiple sequences simultaneously,
   keeping them separate as long as they don't share too many elements.

5. NOISE TOLERANCE: Even with noisy input addresses, SDM often retrieves
   the correct next item because nearby addresses share activated locations.
""")


if __name__ == "__main__":
    run_roman_numerals_demo()
    run_bidirectional_sequence_demo()
    run_multiple_sequences_demo()
    run_sequence_completion_demo()
