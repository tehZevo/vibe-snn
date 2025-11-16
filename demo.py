"""
Demo script for 2D 1-bit Spiking Neural Network

This script demonstrates:
1. Creating a 2D SNN with adjustable parameters
2. Running the network with random input
3. Observing learning dynamics with constant reward
4. Visualizing synapse evolution
"""

import numpy as np
import matplotlib.pyplot as plt
from snn_2d import SpikingNeuralNetwork2D


def create_random_spike_pattern(height, width, density=0.1):
    """Create a random binary spike pattern."""
    return (np.random.rand(height, width) < density).astype(np.uint8)


def create_moving_spike(height, width, position, radius=2):
    """Create a spike pattern with activity in a circular region."""
    pattern = np.zeros((height, width), dtype=np.uint8)
    y, x = np.ogrid[:height, :width]
    mask = (x - position[1])**2 + (y - position[0])**2 <= radius**2
    pattern[mask] = 1
    return pattern


def demo_basic():
    """Basic demo: random inputs with constant reward."""
    print("=" * 60)
    print("Demo 1: Basic SNN with Random Inputs")
    print("=" * 60)

    # Create network
    lattice_size = (16, 16)
    kernel_size = 3
    refractory_period = 2

    snn = SpikingNeuralNetwork2D(
        lattice_size=lattice_size,
        kernel_size=kernel_size,
        refractory_period=refractory_period
    )

    print(f"Network created:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Kernel size: {kernel_size}x{kernel_size}")
    print(f"  Refractory period: {refractory_period} steps")
    print()

    # Generate random input sequence
    timesteps = 50
    input_density = 0.2
    input_sequence = np.array([
        create_random_spike_pattern(*lattice_size, density=input_density)
        for _ in range(timesteps)
    ])

    print(f"Running network for {timesteps} timesteps...")
    print(f"Input spike density: {input_density:.1%}")
    print()

    # Run with learning (constant reward = 1)
    output_sequence = snn.run(input_sequence, learn=True)

    # Analyze results
    input_activity = input_sequence.mean(axis=(1, 2))
    output_activity = output_sequence.mean(axis=(1, 2))

    print("Results:")
    print(f"  Average input activity: {input_activity.mean():.3f}")
    print(f"  Average output activity: {output_activity.mean():.3f}")
    print(f"  Output spikes: {output_sequence.sum()} total")
    print()

    # Synapse statistics
    stats = snn.get_synapse_stats()
    print("Synapse statistics after learning:")
    print(f"  Mean weight: {stats['mean']:.3f}")
    print(f"  Active synapses: {stats['sum']}/{stats['total']}")
    print(f"  Sparsity: {stats['sparsity']:.1%}")
    print()

    return snn, input_sequence, output_sequence


def demo_moving_pattern():
    """Demo with a moving spike pattern."""
    print("=" * 60)
    print("Demo 2: SNN with Moving Spike Pattern")
    print("=" * 60)

    # Create network
    lattice_size = (20, 20)
    kernel_size = 5
    refractory_period = 3

    snn = SpikingNeuralNetwork2D(
        lattice_size=lattice_size,
        kernel_size=kernel_size,
        refractory_period=refractory_period
    )

    print(f"Network created:")
    print(f"  Lattice size: {lattice_size}")
    print(f"  Kernel size: {kernel_size}x{kernel_size}")
    print(f"  Refractory period: {refractory_period} steps")
    print()

    # Generate moving pattern
    timesteps = 30
    input_sequence = []

    for t in range(timesteps):
        # Move in a circle
        angle = 2 * np.pi * t / timesteps
        center_y = int(10 + 5 * np.sin(angle))
        center_x = int(10 + 5 * np.cos(angle))
        pattern = create_moving_spike((center_y, center_x), *lattice_size, radius=3)
        input_sequence.append(pattern)

    input_sequence = np.array(input_sequence)

    print(f"Running network with moving circular pattern...")
    print(f"Timesteps: {timesteps}")
    print()

    # Run with learning
    output_sequence = snn.run(input_sequence, learn=True)

    # Analyze
    print("Results:")
    print(f"  Total input spikes: {input_sequence.sum()}")
    print(f"  Total output spikes: {output_sequence.sum()}")
    print()

    stats = snn.get_synapse_stats()
    print("Final synapse statistics:")
    print(f"  Mean weight: {stats['mean']:.3f}")
    print(f"  Sparsity: {stats['sparsity']:.1%}")
    print()

    return snn, input_sequence, output_sequence


def demo_visualization():
    """Demo with visualization of network dynamics."""
    print("=" * 60)
    print("Demo 3: Visualization of Network Dynamics")
    print("=" * 60)

    # Create a smaller network for visualization
    lattice_size = (12, 12)
    kernel_size = 3
    refractory_period = 2

    snn = SpikingNeuralNetwork2D(
        lattice_size=lattice_size,
        kernel_size=kernel_size,
        refractory_period=refractory_period
    )

    # Generate input
    timesteps = 20
    input_sequence = np.array([
        create_random_spike_pattern(*lattice_size, density=0.3)
        for _ in range(timesteps)
    ])

    # Run
    output_sequence = snn.run(input_sequence, learn=True)

    print(f"Network simulation complete.")
    print(f"Creating visualization...")
    print()

    # Create visualization
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('SNN Activity Over Time (First 10 steps)', fontsize=14)

    for t in range(min(10, timesteps)):
        row = t // 5
        col = t % 5

        # Combine input (blue) and output (red) for visualization
        vis = np.zeros((*lattice_size, 3))
        vis[:, :, 0] = output_sequence[t]  # Red for output
        vis[:, :, 2] = input_sequence[t]   # Blue for input

        axes[row, col].imshow(vis, interpolation='nearest')
        axes[row, col].set_title(f't={t}')
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.savefig('snn_activity.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to: snn_activity.png")
    print("  Blue = Input spikes")
    print("  Red = Output spikes")
    print("  Purple = Both")
    print()

    # Visualize synapse weights for center neuron
    center = (lattice_size[0] // 2, lattice_size[1] // 2)
    center_synapses = snn.synapses[center[0], center[1]]

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(center_synapses, cmap='binary', interpolation='nearest')
    ax.set_title(f'Synaptic Weights for Center Neuron {center}')
    ax.set_xlabel('Kernel X')
    ax.set_ylabel('Kernel Y')

    # Add grid
    for i in range(kernel_size + 1):
        ax.axhline(i - 0.5, color='gray', linewidth=0.5)
        ax.axvline(i - 0.5, color='gray', linewidth=0.5)

    # Add values
    for i in range(kernel_size):
        for j in range(kernel_size):
            ax.text(j, i, str(center_synapses[i, j]),
                   ha='center', va='center', color='red', fontsize=12, weight='bold')

    plt.tight_layout()
    plt.savefig('snn_synapses.png', dpi=150, bbox_inches='tight')
    print("Saved synapse visualization to: snn_synapses.png")
    print()


def demo_learning_dynamics():
    """Demo showing evolution of synapses over time."""
    print("=" * 60)
    print("Demo 4: Learning Dynamics")
    print("=" * 60)

    lattice_size = (10, 10)
    kernel_size = 3
    refractory_period = 2

    snn = SpikingNeuralNetwork2D(
        lattice_size=lattice_size,
        kernel_size=kernel_size,
        refractory_period=refractory_period
    )

    # Track synapse statistics over time
    epochs = 10
    steps_per_epoch = 20
    synapse_means = []

    print(f"Training for {epochs} epochs...")
    print()

    for epoch in range(epochs):
        # Generate fresh input
        input_sequence = np.array([
            create_random_spike_pattern(*lattice_size, density=0.25)
            for _ in range(steps_per_epoch)
        ])

        # Run with learning
        output_sequence = snn.run(input_sequence, learn=True)

        # Track statistics
        stats = snn.get_synapse_stats()
        synapse_means.append(stats['mean'])

        print(f"Epoch {epoch + 1}/{epochs}: "
              f"synapse mean = {stats['mean']:.3f}, "
              f"output spikes = {output_sequence.sum()}")

    print()
    print("Learning complete!")
    print(f"Initial synapse mean: {synapse_means[0]:.3f}")
    print(f"Final synapse mean: {synapse_means[-1]:.3f}")
    print()

    # Plot learning curve
    plt.figure(figsize=(10, 5))
    plt.plot(synapse_means, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('Epoch')
    plt.ylabel('Mean Synapse Weight')
    plt.title('Evolution of Synaptic Weights During Learning')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150, bbox_inches='tight')
    print("Saved learning curve to: learning_curve.png")
    print()


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)

    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "2D 1-bit Spiking Neural Network Demo" + " " * 11 + "║")
    print("╚" + "=" * 58 + "╝")
    print()

    # Run demos
    try:
        demo_basic()
        print("\n")

        demo_moving_pattern()
        print("\n")

        demo_learning_dynamics()
        print("\n")

        demo_visualization()
        print("\n")

        print("=" * 60)
        print("All demos completed successfully!")
        print("=" * 60)

    except ImportError as e:
        print(f"Note: Visualization demos skipped (matplotlib not available)")
        print(f"Error: {e}")
        print()
        print("Core functionality demonstrated successfully!")
