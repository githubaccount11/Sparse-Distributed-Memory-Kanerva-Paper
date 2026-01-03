#!/usr/bin/env python3
"""
Sparse Distributed Memory (SDM) Demonstration Runner
====================================================

This script runs demonstrations of Kanerva's Sparse Distributed Memory,
showcasing two classic examples from his 1988 book:

1. Circle Prototype Construction
   - Shows how SDM extracts stable patterns from noisy examples
   - Demonstrates prototype formation similar to human concept learning

2. Roman Numerals Sequence Recall
   - Shows how SDM stores and recalls ordered sequences
   - Demonstrates temporal association and sequence completion

Usage:
    python main.py           # Run all demos
    python main.py circle    # Run only circle prototype demo
    python main.py roman     # Run only Roman numerals demo
    python main.py quick     # Run quick version (main demos only)
    python main.py --help    # Show help

Reference:
    Kanerva, P. (1988). Sparse Distributed Memory. MIT Press.
"""

import sys

# Import demo functions from flat files
from circle_example import run_circle_prototype_demo, run_shape_discrimination_demo
from roman_example import (
    run_roman_numerals_demo,
    run_bidirectional_sequence_demo,
    run_multiple_sequences_demo,
    run_sequence_completion_demo
)


def print_banner():
    """Print the main banner."""
    banner = """
======================================================================
   _____ _____  __  __
  / ____|  __ \\|  \\/  |   Sparse Distributed Memory
 | (___ | |  | | \\  / |   Implementation & Demonstrations
  \\___ \\| |  | | |\\/| |
  ____) | |__| | |  | |   Based on Pentti Kanerva's work (1988)
 |_____/|_____/|_|  |_|
======================================================================
"""
    print(banner)


def print_help():
    """Print help information."""
    print(__doc__)
    print("""
Available Commands:
-------------------
    python main.py              Run all demonstrations
    python main.py all          Run all demonstrations
    python main.py circle       Run Circle Prototype demo only
    python main.py roman        Run Roman Numerals demos only
    python main.py quick        Run quick version (main demos only)
    python main.py --help       Show this help message
    python main.py -h           Show this help message

Demo Descriptions:
------------------
Circle Prototype:
    Demonstrates how SDM extracts a clean prototype pattern from many
    noisy examples. This simulates how humans form concept prototypes.

Roman Numerals:
    Demonstrates how SDM stores and recalls ordered sequences using
    temporal associations. Shows forward/backward recall, sequence
    completion from any starting point, and handling of noisy inputs.
""")


def run_circle_demos():
    """Run all circle-related demonstrations."""
    print("\n" + "=" * 70)
    print("     CIRCLE PROTOTYPE DEMONSTRATIONS")
    print("=" * 70 + "\n")
    
    run_circle_prototype_demo()
    run_shape_discrimination_demo()


def run_roman_demos():
    """Run all Roman numerals demonstrations."""
    print("\n" + "=" * 70)
    print("     ROMAN NUMERALS SEQUENCE DEMONSTRATIONS")
    print("=" * 70 + "\n")
    
    run_roman_numerals_demo()
    run_bidirectional_sequence_demo()
    run_multiple_sequences_demo()
    run_sequence_completion_demo()


def run_quick_demos():
    """Run quick versions (main demos only)."""
    print("\n" + "=" * 70)
    print("     QUICK DEMONSTRATION MODE")
    print("=" * 70 + "\n")
    
    run_circle_prototype_demo()
    print("\n" + "-" * 70 + "\n")
    run_roman_numerals_demo()


def run_all_demos():
    """Run all demonstrations."""
    run_circle_demos()
    print("\n" + "=" * 70)
    print("=" * 70 + "\n")
    run_roman_demos()


def main():
    """Main entry point."""
    print_banner()
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        
        if arg in ['--help', '-h', 'help']:
            print_help()
        elif arg == 'circle':
            run_circle_demos()
        elif arg == 'roman':
            run_roman_demos()
        elif arg == 'quick':
            run_quick_demos()
        elif arg == 'all':
            run_all_demos()
        else:
            print(f"Unknown command: {arg}")
            print("Use 'python main.py --help' for available commands.")
            sys.exit(1)
    else:
        # Default: run all demos
        run_all_demos()
    
    # Final summary
    print("\n" + "=" * 70)
    print("     DEMONSTRATION COMPLETE")
    print("=" * 70)
    print("""
Thank you for exploring Sparse Distributed Memory!

Files:
  - sdm_core.py      Core SDM implementation
  - circle_example.py Circle prototype demo
  - roman_example.py  Roman numerals sequence demo

Reference: Kanerva, P. (1988). Sparse Distributed Memory. MIT Press.
""")


if __name__ == "__main__":
    main()
