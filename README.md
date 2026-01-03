# Sparse Distributed Memory (SDM) Implementation

A Python implementation of **Sparse Distributed Memory** based on Pentti Kanerva's seminal 1988 work. This project demonstrates two classic examples from his book: **Prototype Construction (Circle Example)** and **Sequence Recall (Roman Numerals Example)**.

## Overview

Sparse Distributed Memory is a mathematical model of human long-term memory that uses high-dimensional binary vectors and sparse addressing. It demonstrates how associative memory systems can:

- **Form prototypes** from noisy examples
- **Store and recall sequences** through temporal associations  
- **Recover patterns** from partial or corrupted cues
- **Generalize** across similar but distinct inputs

### Key Concepts

| Concept | Description |
|---------|-------------|
| **Hard Locations** | Fixed random reference points in the address space (typically 1,000-10,000) |
| **Access Radius** | Hamming distance threshold determining which locations are activated |
| **Counters** | Integer accumulators at each hard location for each data bit |
| **Write Operation** | Distributes data across all activated locations (+1/-1 for 1/0 bits) |
| **Read Operation** | Sums counters from activated locations and thresholds to get binary output |

## Project Structure

```
SDM/
├── sdm/
│   ├── __init__.py          # Package initialization
│   └── core.py              # Core SDM implementation
├── examples/
│   ├── __init__.py          # Examples package
│   ├── circle_prototype.py  # Circle prototype construction demo
│   └── roman_numerals.py    # Roman numerals sequence demo
├── run_demos.py             # Main demonstration runner
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Installation

### Requirements

- Python 3.7+
- NumPy

### Setup (Option 1: pip install - Recommended)

```bash
# Clone or download the project
cd SDM

# Install the package in development mode
pip install -e .

# Now you can run from anywhere
python run_demos.py
```

### Setup (Option 2: PYTHONPATH)

```bash
# Clone or download the project
cd SDM

# Install dependencies
pip install -r requirements.txt

# Set PYTHONPATH and run
PYTHONPATH=$PWD python run_demos.py
```

### Setup (Option 3: Direct run)

```bash
# Clone or download the project
cd SDM

# Install dependencies
pip install numpy

# Run directly from the SDM directory
python run_demos.py
```

## Running the Demonstrations

### Run All Demos

```bash
python run_demos.py
```

### Run Specific Demos

```bash
# Circle prototype construction only
python run_demos.py circle

# Roman numerals sequence only
python run_demos.py roman

# Quick mode (main demos only)
python run_demos.py quick

# Show help
python run_demos.py --help
```

### Run Individual Example Files

```bash
# Circle prototype demo
python examples/circle_prototype.py

# Roman numerals demo
python examples/roman_numerals.py
```

## Demonstrations Explained

### 1. Circle Prototype Construction

This demonstration shows how SDM can extract a clean prototype pattern from multiple noisy examples.

**Concept:**
1. Create an ideal circle pattern (16×16 binary bitmap)
2. Generate 50 noisy versions (15% random bit flips each)
3. Store all noisy versions at the same address
4. Read back from that address - SDM returns the prototype!

**Why it works:** The consistent bits (the actual circle) accumulate in the counters while random noise cancels out.

```
Sample Output:

Ideal Circle          Retrieved Prototype
----------------      ----------------
    ████████              ████████    
  ██        ██          ██        ██  
 █            █        █            █ 
█              █      █              █
█              █      █              █
 █            █        █            █ 
  ██        ██          ██        ██  
    ████████              ████████    

Similarity: 98.4% (252/256 bits matching)
```

**Applications:** This mirrors how humans form concept prototypes - seeing many different chairs leads to an idealized mental "chair prototype."

### 2. Roman Numerals Sequence Recall

This demonstration shows how SDM stores and recalls ordered sequences.

**Concept:**
1. Encode each Roman numeral (I-X) as a random binary vector
2. Store links: I→II, II→III, III→IV, etc.
3. To recall: read from "I", get "II", read from "II", get "III"...
4. The sequence plays back!

**What's demonstrated:**
- Forward sequence recall (I → X)
- Starting from any point (V → VI → VII...)
- Bidirectional recall (forward AND backward)
- Noise tolerance (recognizing "V" even with 20% corrupted bits)
- Multiple sequence storage

```
Sample Output:

Sequence to store: I -> II -> III -> IV -> V -> VI -> VII -> VIII -> IX -> X

Forward Recall:
Step 0: I -> Step 1: II (97%) -> Step 2: III (96%) -> ... -> Step 10: END

Recalled sequence: I -> II -> III -> IV -> V -> VI -> VII -> VIII -> IX -> X
Expected sequence: I -> II -> III -> IV -> V -> VI -> VII -> VIII -> IX -> X
Accuracy: 10/10 (100%)
```

**Applications:** This models how we recall sequences like the alphabet, phone numbers, or learned procedures.

## API Reference

### SparseDistributedMemory Class

```python
from sdm import SparseDistributedMemory

# Initialize SDM
sdm = SparseDistributedMemory(
    address_length=256,      # Bits in address vectors
    word_length=256,         # Bits in data words
    num_hard_locations=1000, # Number of physical memory locations
    access_radius=None,      # Auto-calculated if None
    seed=42                  # Random seed for reproducibility
)

# Write data at an address
num_activated = sdm.write(address_vector, data_vector)

# Read data from an address
output_vector, num_activated = sdm.read(address_vector)

# Iterative read (pattern cleanup)
cleaned, iterations, converged = sdm.iterative_read(noisy_input)

# Get statistics
stats = sdm.get_statistics()
```

### Utility Functions

```python
from sdm import (
    create_random_binary_vector,  # Generate random binary vector
    add_noise_to_vector,          # Add random bit flips
    vectors_to_string,            # Convert vector to string
    string_to_vector              # Convert string to vector
)
```

## Mathematical Background

### Address Space
- Uses N-dimensional binary vectors (typically N=256 or N=1000)
- Hard locations are random points in this 2^N space
- Any address activates locations within Hamming distance ≤ access_radius

### Write Operation
For each activated location, for each bit position:
- Counter += +1 if data bit is 1
- Counter += -1 if data bit is 0

### Read Operation  
1. Sum counters from all activated locations
2. Threshold: output bit = 1 if sum > 0, else 0

### Why It Works
- High-dimensional binary vectors are quasi-orthogonal
- Random N-bit vectors differ in ~N/2 positions
- Similar patterns activate overlapping locations
- Noise cancels out; consistent signals accumulate

## Key Insights

### From the Circle Demo
1. **Prototype Formation**: Shared structure dominates over random noise
2. **Noise Tolerance**: Consistent information accumulates, noise averages out
3. **Content-Addressability**: Retrieve by similarity, not by location
4. **Pattern Cleanup**: Iterative reading converges toward stored patterns

### From the Roman Numerals Demo
1. **Temporal Association**: Store (current → next) pairs
2. **Sequence Completion**: Follow the chain from any starting point
3. **Bidirectional Storage**: Use separate address spaces for each direction
4. **Multiple Sequences**: Different sequences coexist if sufficiently distinct

## References

- **Kanerva, P. (1988)**. *Sparse Distributed Memory*. MIT Press.
- **Kanerva, P. (2009)**. "Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors." *Cognitive Computation*, 1(2), 139-159.
- **Plate, T. (2003)**. *Holographic Reduced Representation: Distributed Representation for Cognitive Structures*. CSLI Publications.

## License

This implementation is provided for educational purposes to demonstrate Kanerva's SDM concepts.

## Acknowledgments

This implementation is based on the foundational work of **Pentti Kanerva** at NASA Ames Research Center and the Research Institute for Advanced Computer Science (RIACS). His work on Sparse Distributed Memory has influenced fields ranging from cognitive science to machine learning.
