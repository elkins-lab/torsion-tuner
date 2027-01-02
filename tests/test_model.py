import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

from torsiontuner.model import DEFAULT_MAX_DELTA, FineTunerGNN


def test_model_forward() -> None:
    key = jr.PRNGKey(0)
    n_nodes = 10
    node_dim = 20
    hidden_dim = 32
    out_dim = 2
    n_layers = 2

    model = FineTunerGNN(node_dim, hidden_dim, out_dim, n_layers, key)

    x = jr.normal(key, (n_nodes, node_dim))
    adj = jnp.ones((n_nodes, n_nodes))
    edge_features = jr.normal(key, (n_nodes, n_nodes, 1))

    out = model(x, adj, edge_features)
    assert out.shape == (n_nodes, out_dim)
    assert not jnp.any(jnp.isnan(out))


def test_model_output_is_bounded() -> None:
    """
    Predicted deltas stay within +/- max_delta, whatever the hidden activations.

    Unbounded, the head reached 76 radians -- twelve turns -- on the 2RN7
    benchmark, because the kinematics and the shift predictor see only the angle
    modulo 2*pi and so never object.
    """
    key = jr.PRNGKey(0)
    max_delta = 0.4
    model = FineTunerGNN(20, 32, 2, 2, key, max_delta=max_delta)

    # Drive the layers hard: large features and a dense adjacency.
    x = jr.normal(key, (12, 20)) * 50.0
    adj = jnp.ones((12, 12))
    edge_features = jr.normal(key, (12, 12, 1)) * 50.0

    # A trained head, not the zero one it starts with.
    model = eqx.tree_at(
        lambda m: m.output_head.weight, model, jnp.full_like(model.output_head.weight, 5.0)
    )

    out = model(x, adj, edge_features)
    assert jnp.all(jnp.abs(out) <= max_delta)
    assert not jnp.any(jnp.isnan(out))


def test_model_starts_at_no_adjustment() -> None:
    """
    The output head starts at zero, so refinement begins at the input structure.

    This also keeps tanh off its saturated tails at step 0, where its gradient
    vanishes and training would never start.
    """
    model = FineTunerGNN(20, 32, 2, 2, jr.PRNGKey(0))
    x = jr.normal(jr.PRNGKey(1), (8, 20))
    out = model(x, jnp.ones((8, 8)), jr.normal(jr.PRNGKey(2), (8, 8, 1)))

    assert jnp.all(out == 0.0)

    # The gradient is not zero, or nothing could ever move off that start.
    def loss(m: FineTunerGNN) -> jnp.ndarray:
        return jnp.sum(m(x, jnp.ones((8, 8)), jr.normal(jr.PRNGKey(2), (8, 8, 1))) ** 2) + jnp.sum(
            m(x, jnp.ones((8, 8)), jr.normal(jr.PRNGKey(2), (8, 8, 1)))
        )

    grads = eqx.filter_grad(loss)(model)
    assert jnp.any(grads.output_head.weight != 0.0)


def test_model_default_max_delta_is_a_nudge() -> None:
    """The default bound is about a radian: a nudge, not a rebuild."""
    assert 0.0 < DEFAULT_MAX_DELTA <= 1.0
    model = FineTunerGNN(20, 32, 2, 2, jr.PRNGKey(0))
    assert model.max_delta == DEFAULT_MAX_DELTA


if __name__ == "__main__":
    test_model_forward()
    test_model_output_is_bounded()
    test_model_starts_at_no_adjustment()
    print("Model tests passed!")
