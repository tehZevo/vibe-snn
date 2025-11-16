"""
2D 1-bit Spiking Neural Network with Hebbian Learning and Reward Modulation

Features:
- 2D lattice of binary neurons
- Local connectivity via mxm kernel
- OR-based spike generation (spike if any gated input is on)
- Refractory period of N steps
- Hebbian learning: fire together wire together
- Reward-modulated synapse plasticity
"""

import numpy as np
from typing import Tuple, Optional


class SpikingNeuralNetwork2D:
    """
    2D 1-bit Spiking Neural Network with local connectivity.

    Parameters:
    -----------
    lattice_size : tuple of (height, width)
        Size of the 2D neuron lattice
    kernel_size : int
        Size of the local connectivity kernel (must be odd)
    refractory_period : int
        Number of steps a neuron remains in refractory state after firing
    """

    def __init__(
        self,
        lattice_size: Tuple[int, int] = (32, 32),
        kernel_size: int = 3,
        refractory_period: int = 3
    ):
        self.height, self.width = lattice_size
        self.kernel_size = kernel_size
        self.refractory_period = refractory_period

        # Ensure kernel size is odd
        assert kernel_size % 2 == 1, "Kernel size must be odd"
        self.kernel_radius = kernel_size // 2

        # Network state (1-bit: 0 or 1)
        self.spikes = np.zeros((self.height, self.width), dtype=np.uint8)
        self.prev_spikes = np.zeros((self.height, self.width), dtype=np.uint8)

        # Refractory counters (0 = ready, >0 = in refractory)
        self.refractory = np.zeros((self.height, self.width), dtype=np.int32)

        # Synapses: local kernel for each neuron (1=pass, 0=block)
        # Shape: (height, width, kernel_size, kernel_size)
        self.synapses = np.ones(
            (self.height, self.width, kernel_size, kernel_size),
            dtype=np.uint8
        )

        # Eligibility traces for each synapse
        self.traces = np.zeros_like(self.synapses, dtype=np.float32)

        # Store pre-synaptic activity for learning
        self.pre_activity = np.zeros((self.height, self.width), dtype=np.uint8)

    def get_local_input(self, x: int, y: int, input_spikes: np.ndarray) -> np.ndarray:
        """
        Get the local neighborhood input for neuron at position (x, y).
        Handles boundary conditions with zero-padding.

        Returns:
        --------
        local_input : np.ndarray of shape (kernel_size, kernel_size)
        """
        local_input = np.zeros((self.kernel_size, self.kernel_size), dtype=np.uint8)

        for ki in range(self.kernel_size):
            for kj in range(self.kernel_size):
                # Calculate source position in input
                src_x = x + ki - self.kernel_radius
                src_y = y + kj - self.kernel_radius

                # Check bounds
                if 0 <= src_x < self.height and 0 <= src_y < self.width:
                    local_input[ki, kj] = input_spikes[src_x, src_y]

        return local_input

    def step(self, input_spikes: np.ndarray) -> np.ndarray:
        """
        Perform one time step of the network.

        Parameters:
        -----------
        input_spikes : np.ndarray of shape (height, width)
            Binary input spike pattern

        Returns:
        --------
        spikes : np.ndarray of shape (height, width)
            Binary output spike pattern
        """
        # Store previous spikes for learning
        self.prev_spikes = self.spikes.copy()
        self.pre_activity = input_spikes.copy()

        # New spike array
        new_spikes = np.zeros((self.height, self.width), dtype=np.uint8)

        # Process each neuron
        for i in range(self.height):
            for j in range(self.width):
                # Skip if in refractory period
                if self.refractory[i, j] > 0:
                    self.refractory[i, j] -= 1
                    continue

                # Get local input
                local_input = self.get_local_input(i, j, input_spikes)

                # Apply synaptic gates (element-wise AND)
                gated_input = local_input & self.synapses[i, j]

                # Spike if ANY gated input is on (OR operation)
                if np.any(gated_input):
                    new_spikes[i, j] = 1
                    # Enter refractory period
                    self.refractory[i, j] = self.refractory_period

        self.spikes = new_spikes
        return self.spikes

    def update_traces(self):
        """
        Update eligibility traces based on Hebbian rule:
        - Trace -> 1 if pre fires then post fires (pre->post)
        - Trace -> 0 if post fires then pre fires (post->pre)
        """
        for i in range(self.height):
            for j in range(self.width):
                # Get local pre-synaptic activity
                local_pre = self.get_local_input(i, j, self.pre_activity)

                # Post-synaptic activity (current neuron)
                post_spike = self.spikes[i, j]

                # Update traces for this neuron's synapses
                for ki in range(self.kernel_size):
                    for kj in range(self.kernel_size):
                        pre_spike = local_pre[ki, kj]

                        # Hebbian rule:
                        # If pre fired and post fired -> strengthen (trace = 1)
                        if pre_spike == 1 and post_spike == 1:
                            self.traces[i, j, ki, kj] = 1.0
                        # If post fired but pre didn't -> weaken (trace = 0)
                        elif pre_spike == 0 and post_spike == 1:
                            self.traces[i, j, ki, kj] = 0.0
                        # Otherwise, keep trace as is (decay could be added here)

    def apply_reward(self, reward: int = 1):
        """
        Apply reward-modulated plasticity.
        Synapses are updated towards their trace values when reward is present.

        Parameters:
        -----------
        reward : int (0 or 1)
            Binary reward signal
        """
        if reward == 1:
            # Update synapses to trace values (1-bit: round to 0 or 1)
            self.synapses = (self.traces >= 0.5).astype(np.uint8)

    def run(
        self,
        input_sequence: np.ndarray,
        reward_sequence: Optional[np.ndarray] = None,
        learn: bool = True
    ) -> np.ndarray:
        """
        Run the network for a sequence of inputs.

        Parameters:
        -----------
        input_sequence : np.ndarray of shape (timesteps, height, width)
            Sequence of binary input patterns
        reward_sequence : np.ndarray of shape (timesteps,), optional
            Sequence of binary reward signals. If None, constant reward=1
        learn : bool
            Whether to apply learning rules

        Returns:
        --------
        output_sequence : np.ndarray of shape (timesteps, height, width)
            Sequence of output spike patterns
        """
        timesteps = input_sequence.shape[0]
        output_sequence = np.zeros_like(input_sequence)

        # Default to constant reward if not provided
        if reward_sequence is None:
            reward_sequence = np.ones(timesteps, dtype=np.uint8)

        for t in range(timesteps):
            # Forward pass
            output_sequence[t] = self.step(input_sequence[t])

            # Learning
            if learn:
                self.update_traces()
                self.apply_reward(reward_sequence[t])

        return output_sequence

    def reset(self):
        """Reset network state (spikes and refractory periods)."""
        self.spikes = np.zeros((self.height, self.width), dtype=np.uint8)
        self.prev_spikes = np.zeros((self.height, self.width), dtype=np.uint8)
        self.refractory = np.zeros((self.height, self.width), dtype=np.int32)
        self.pre_activity = np.zeros((self.height, self.width), dtype=np.uint8)

    def get_synapse_stats(self) -> dict:
        """Get statistics about the synaptic weights."""
        return {
            'mean': float(self.synapses.mean()),
            'sum': int(self.synapses.sum()),
            'total': int(self.synapses.size),
            'sparsity': 1.0 - float(self.synapses.mean())
        }
