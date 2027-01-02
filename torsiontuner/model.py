import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

# Largest backbone torsion adjustment the model may predict, in radians.
DEFAULT_MAX_DELTA = 1.0


class GNNLayer(eqx.Module):
    """
    A single Graph Neural Network layer that processes node and edge features.

    This layer uses message passing to update node representations by averaging
    information from neighbors, weighted by edge features (e.g., distances).
    """

    lin_node: eqx.nn.Linear
    lin_edge: eqx.nn.Linear
    lin_out: eqx.nn.Linear

    def __init__(self, node_dim: int, out_dim: int, key: jnp.ndarray) -> None:
        keys = jr.split(key, 3)
        self.lin_node = eqx.nn.Linear(node_dim, out_dim, key=keys[0])
        self.lin_edge = eqx.nn.Linear(1, out_dim, key=keys[1])  # 1D edge feature: distance
        self.lin_out = eqx.nn.Linear(out_dim, out_dim, key=keys[2])

    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray, edge_features: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass of the GNN layer.

        Args:
            x: Node features of shape (n_nodes, node_dim).
            adj: Adjacency matrix of shape (n_nodes, n_nodes).
            edge_features: Edge features of shape (n_nodes, n_nodes, 1).

        Returns:
            Updated node features of shape (n_nodes, out_dim).
        """
        h = jax.vmap(self.lin_node)(x)

        # Message passing with edge features, averaged over each node's
        # neighbours:
        #
        #   m_i = (1 / |N(i)|) * sum_j adj_ij * (h_j + lin_edge(e_ij))
        #
        # The mean rather than the sum, because a residue's neighbour count
        # varies with how densely its part of the structure is packed -- the
        # 10 A contact cutoff gives a mean degree of about 13 on a globular
        # protein -- and summing lets activations grow with that count and with
        # depth. Three layers of unnormalised sums drove the output head far
        # into the saturated tails of its tanh, where the gradient is zero and
        # every residue pins to +/- max_delta.

        # Project edge features
        e_proj = jax.vmap(jax.vmap(self.lin_edge))(edge_features)  # (n, n, out_dim)

        # Combine messages
        # h[None, :, :] has shape (1, n, out_dim)
        # e_proj has shape (n, n, out_dim)
        messages = (h[None, :, :] + e_proj) * adj[:, :, None]

        # Guard isolated nodes: a degree of zero would divide by zero, and such
        # a node simply receives no messages.
        degree = jnp.maximum(jnp.sum(adj, axis=1, keepdims=True), 1.0)
        m = jnp.sum(messages, axis=1) / degree

        # Update
        out = jax.nn.relu(h + m)
        return out


class FineTunerGNN(eqx.Module):
    """
    The main Graph Neural Network model for structural refinement.

    It consists of several GNN layers followed by an output head that predicts
    delta dihedrals for each residue, squashed to +/- ``max_delta`` radians.

    The bound is what makes the prediction a *nudge*. Torsions are periodic, so
    an unbounded head is free to wander several full turns round the circle: the
    kinematics and the shift predictor see only the angle modulo 2*pi, and
    nothing in the data terms objects. Only ``mean(deltas ** 2)`` does, and it
    objects to the winding number rather than to the size of the adjustment.
    Unbounded, the deltas reached 76 radians -- twelve turns -- on the 2RN7
    benchmark, and the resulting tug of war against that penalty made the
    training loss oscillate by a factor of two between neighbouring steps.

    The output head starts at zero, so refinement begins at the input structure
    and grows outward. Without that the squashing function starts saturated,
    where its gradient vanishes.
    """

    layers: list
    output_head: eqx.nn.Linear
    max_delta: float = eqx.field(static=True)

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int,
        out_dim: int,
        n_layers: int,
        key: jnp.ndarray,
        max_delta: float = DEFAULT_MAX_DELTA,
    ) -> None:
        keys = jr.split(key, n_layers + 1)
        self.layers = []
        curr_dim = node_dim
        for i in range(n_layers):
            self.layers.append(GNNLayer(curr_dim, hidden_dim, key=keys[i]))
            curr_dim = hidden_dim

        head = eqx.nn.Linear(hidden_dim, out_dim, key=keys[-1])
        # Start from "no adjustment": zero weights keep tanh off its saturated
        # tails, where the gradient is zero.
        head = eqx.tree_at(lambda h: h.weight, head, jnp.zeros_like(head.weight))
        if head.bias is not None:
            head = eqx.tree_at(lambda h: h.bias, head, jnp.zeros_like(head.bias))
        self.output_head = head
        self.max_delta = max_delta

    def __call__(self, x: jnp.ndarray, adj: jnp.ndarray, edge_features: jnp.ndarray) -> jnp.ndarray:
        """
        Predict structural adjustments.

        Args:
            x: Input node features (one-hot residue types).
            adj: Adjacency matrix (sequential + spatial).
            edge_features: Edge features (normalized distances).

        Returns:
            Predicted delta dihedrals (delta_phi, delta_psi) for each residue,
            each in (-max_delta, +max_delta) radians.
        """
        for layer in self.layers:
            x = layer(x, adj, edge_features)

        # Predict delta dihedrals, bounded to +/- max_delta radians
        out = jax.vmap(self.output_head)(x)
        return self.max_delta * jnp.tanh(out)
