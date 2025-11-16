# vibe-snn

A 2D 1-bit Spiking Neural Network (SNN) implementation with Hebbian learning and reward modulation.

## Features

- **2D Lattice Architecture**: Configurable grid of binary neurons
- **Local Connectivity**: Each neuron connects to its neighbors via an adjustable mxm kernel
- **Binary Computation**: All values are 1-bit (0 or 1) for efficient computation
- **OR-based Firing**: Neurons spike if ANY gated input is active
- **Refractory Period**: Neurons rest for N steps after firing
- **Hebbian Learning**: "Fire together, wire together" plasticity rule
- **Reward Modulation**: Synapses update based on eligibility traces when reward is present

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
from snn_2d import SpikingNeuralNetwork2D

# Create a 16x16 network with 3x3 kernels
snn = SpikingNeuralNetwork2D(
    lattice_size=(16, 16),
    kernel_size=3,
    refractory_period=2
)

# Generate random input (20% spike density)
timesteps = 50
input_sequence = (np.random.rand(timesteps, 16, 16) < 0.2).astype(np.uint8)

# Run with learning (constant reward = 1)
output_sequence = snn.run(input_sequence, learn=True)

# Check synapse statistics
stats = snn.get_synapse_stats()
print(f"Mean synapse weight: {stats['mean']:.3f}")
print(f"Sparsity: {stats['sparsity']:.1%}")
```

## Network Dynamics

### Spiking Rule

For each neuron at position (i, j):

1. Get local input from mxm neighborhood
2. Apply synaptic gates: `gated_input = local_input AND synapses`
3. Spike if any gated input is on: `spike = OR(gated_input)`
4. Enter refractory period if spiked

### Learning Rule

**Hebbian Eligibility Traces:**
- Trace → 1 if pre-synaptic fires → post-synaptic fires (strengthen)
- Trace → 0 if post-synaptic fires but pre-synaptic doesn't (weaken)

**Reward Modulation:**
- When reward = 1: Update synapses to trace values
- When reward = 0: No synapse update

This implements a form of reward-modulated spike-timing-dependent plasticity (STDP).

## API Reference

### SpikingNeuralNetwork2D

#### Constructor

```python
SpikingNeuralNetwork2D(
    lattice_size=(32, 32),
    kernel_size=3,
    refractory_period=3
)
```

**Parameters:**
- `lattice_size`: Tuple of (height, width) for the neuron grid
- `kernel_size`: Size of local connectivity kernel (must be odd)
- `refractory_period`: Number of steps neurons remain inactive after firing

#### Methods

**`step(input_spikes)`**
- Perform one simulation timestep
- Returns: Binary spike array of shape (height, width)

**`run(input_sequence, reward_sequence=None, learn=True)`**
- Run network for multiple timesteps
- `input_sequence`: Shape (timesteps, height, width)
- `reward_sequence`: Shape (timesteps,), defaults to constant 1
- `learn`: Whether to apply learning rules
- Returns: Output spike sequence of shape (timesteps, height, width)

**`update_traces()`**
- Update Hebbian eligibility traces

**`apply_reward(reward)`**
- Apply reward-modulated plasticity (reward is 0 or 1)

**`reset()`**
- Reset network state (spikes and refractory periods)

**`get_synapse_stats()`**
- Get dictionary with synapse statistics (mean, sum, total, sparsity)

## Architecture Details

### State Variables

- **spikes**: Current spike state (height × width)
- **refractory**: Refractory counters (height × width)
- **synapses**: Binary synaptic weights (height × width × kernel_size × kernel_size)
- **traces**: Eligibility traces (height × width × kernel_size × kernel_size)

### Memory Efficiency

All binary values use `np.uint8`, making the network extremely memory-efficient:
- 16×16 network with 3×3 kernels: ~37 KB
- 64×64 network with 5×5 kernels: ~2.5 MB

## Running Demos

```bash
python demo.py
```

This runs four demonstrations:

1. **Basic Demo**: Random inputs with constant reward
2. **Moving Pattern**: Circular moving spike pattern
3. **Learning Dynamics**: Track synapse evolution over epochs
4. **Visualization**: Generate plots of activity and synapses

Output files:
- `snn_activity.png`: Spatiotemporal activity visualization
- `snn_synapses.png`: Synapse weight visualization
- `learning_curve.png`: Evolution of synaptic weights

## Examples

### Custom Reward Schedule

```python
# Create varying reward signal
reward_sequence = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0])

# Run with custom reward
output = snn.run(input_sequence, reward_sequence=reward_sequence, learn=True)
```

### Manual Control

```python
# Step-by-step control
for t in range(timesteps):
    # Forward pass
    output = snn.step(input_sequence[t])

    # Manual learning
    snn.update_traces()

    # Apply reward conditionally
    if some_condition:
        snn.apply_reward(reward=1)
```

### Examining Specific Synapses

```python
# Get synapses for neuron at position (5, 5)
neuron_synapses = snn.synapses[5, 5]
print(neuron_synapses)  # 3x3 binary matrix

# Get traces
neuron_traces = snn.traces[5, 5]
print(neuron_traces)  # 3x3 float matrix
```

## Design Principles

1. **Simplicity**: Pure 1-bit computation throughout
2. **Locality**: Only local interactions via fixed-size kernels
3. **Biological Inspiration**: Spiking neurons with refractory periods
4. **Online Learning**: Hebbian plasticity with reward modulation
5. **Efficiency**: Minimal memory footprint using binary arrays

## Future Extensions

Potential enhancements:
- [ ] Trace decay over time
- [ ] Multiple synapse types (excitatory/inhibitory)
- [ ] Homeostatic plasticity
- [ ] Input normalization
- [ ] Structured connectivity patterns
- [ ] GPU acceleration with CuPy

## References

- Hebbian Learning: "Cells that fire together, wire together"
- Reward-modulated STDP
- Spiking Neural Networks (SNNs)
- Cellular Automata

## License

MIT License
