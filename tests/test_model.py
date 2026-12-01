"""VAE: latent mapping and prior, encoder, loss, and a short training run."""

import math

import numpy as np
import pytest
import torch

from ecg_representation.generator import generate_beat, phase_grid
from ecg_representation.model import BeatEncoder, LatentSpace, ParameterAE, ParameterVAE, build_model, normal_log_prob
from ecg_representation.parameters import validate_parameters
from ecg_representation.sampling import sample_joint, sample_rr

RR_RANGE = (0.6, 1.3)


def _model(box, n_samples=128):
    return ParameterVAE(
        box,
        n_samples=n_samples,
        z0=0.0,
        sigma_x=1e-3,
        input_scale=20.0,
        rr_range=RR_RANGE,
        encoder_kwargs={"channels": [16, 32, 32], "kernel_size": 5, "hidden": 64},
    )


def _rr(n, seed=0):
    return sample_rr(*RR_RANGE, n, torch.Generator().manual_seed(seed)).float()


def test_latent_roundtrip(default_box):
    latent = LatentSpace(default_box).double()
    z = sample_joint(default_box, 50, torch.Generator().manual_seed(2))
    assert torch.allclose(latent.to_box(latent.from_box(z)), z, atol=1e-4)


def test_every_latent_value_decodes_to_admissible_parameters(default_box):
    latent = LatentSpace(default_box).double()
    u = torch.randn(200, 15, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 20
    u[0], u[1] = 50.0, -50.0
    validate_parameters(latent.to_box(u))


def test_logistic_prior_is_the_uniform_sampling_distribution(default_box):
    latent = LatentSpace(default_box).double()
    u = torch.linspace(-6, 6, 13, dtype=torch.float64)
    expected = 15 * torch.log(torch.sigmoid(u) * torch.sigmoid(-u))
    assert torch.allclose(latent.log_prior(u.unsqueeze(-1).repeat(1, 15)), expected)
    samples = latent.from_box(sample_joint(default_box, 20000, torch.Generator().manual_seed(3)))
    q = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    empirical = torch.quantile(samples, q, dim=0)
    assert torch.allclose(empirical, torch.logit(q).unsqueeze(-1).expand_as(empirical), atol=0.1)


def test_normal_log_prob_matches_torch():
    u, mu, log_sigma = torch.randn(3, 5), torch.randn(3, 5), torch.randn(3, 5) * 0.3
    expected = torch.distributions.Normal(mu, log_sigma.exp()).log_prob(u).sum(-1)
    assert torch.allclose(normal_log_prob(u, mu, log_sigma), expected, atol=1e-6)


def test_encoder_shapes():
    encoder = BeatEncoder(512, 15)
    mu, log_sigma = encoder(torch.randn(4, 512), _rr(4))
    assert mu.shape == log_sigma.shape == (4, 15)
    assert torch.equal(mu, torch.zeros(4, 15))  # starts at the box centre
    with pytest.raises(ValueError):
        encoder(torch.randn(4, 1, 512), _rr(4))
    with pytest.raises(ValueError, match="RR"):
        encoder(torch.randn(4, 512), _rr(3))


def test_encoder_output_depends_on_rr():
    torch.manual_seed(0)
    encoder = BeatEncoder(128, 15, channels=(8, 16), kernel_size=5, hidden=32)
    torch.nn.init.normal_(encoder.head[-1].weight)
    x = torch.randn(1, 128).repeat(2, 1)
    mu, _ = encoder(x, torch.tensor([0.6, 1.3]))
    assert not torch.allclose(mu[0], mu[1])


def test_decoder_at_rr_1_reproduces_the_fixed_omega_decoder_exactly(default_box):
    model = _model(default_box)
    u = torch.randn(5, 15, generator=torch.Generator().manual_seed(1))
    params = model.latent.to_box(u)
    expected = generate_beat(params, phase_grid(128), 2 * math.pi, 0.0, validate=False)
    assert torch.equal(model.decode(u, torch.ones(5)), expected)


def test_decoder_uses_the_rr_of_each_beat(default_box):
    model = _model(default_box)
    u = torch.zeros(2, 15)
    rr = torch.tensor([0.6, 1.2])
    decoded = model.decode(u, rr)
    params = model.latent.to_box(u)
    for k in range(2):
        expected = generate_beat(params[k], phase_grid(128), 2 * math.pi / float(rr[k]), validate=False)
        assert torch.allclose(decoded[k], expected, atol=1e-7)
    assert not torch.allclose(decoded[0], decoded[1])
    samples = model.decode(torch.zeros(3, 2, 15), rr)
    assert samples.shape == (3, 2, 128) and torch.allclose(samples[2], decoded)


def test_loss_and_gradients(default_box):
    model = _model(default_box)
    rr = _rr(3)
    with torch.no_grad():
        x = model.decode(torch.zeros(3, 15), rr)
    assert x.shape == (3, 128)
    terms = model.loss(x, rr, mc_samples=2)
    assert all(torch.isfinite(value) for value in terms.values())
    terms["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)


def test_build_model_from_run_config(default_box):
    run_config = {
        "box": default_box.to_dict(),
        "n_samples": 128,
        "z0": 0.0,
        "sigma_x": 1e-3,
        "input_scale": 20.0,
        "rr_range": list(RR_RANGE),
        "encoder": {"channels": [8, 16], "kernel_size": 5, "hidden": 32},
    }
    model = build_model(run_config)
    build_model(run_config).load_state_dict(model.state_dict())
    assert len(list(model.generator.parameters())) == 0  # the decoder is fixed


def test_ae_loss_is_deterministic_without_kl(default_box):
    vae = _model(default_box)
    ae = ParameterAE(
        default_box,
        n_samples=128,
        z0=0.0,
        sigma_x=1e-3,
        input_scale=20.0,
        rr_range=RR_RANGE,
        encoder_kwargs={"channels": [16, 32, 32], "kernel_size": 5, "hidden": 64},
    )
    ae.load_state_dict(vae.state_dict())
    rr = _rr(3)
    with torch.no_grad():
        x = ae.decode(torch.zeros(3, 15), rr)
    first, second = ae.loss(x, rr), ae.loss(x, rr)
    assert float(first["kl"]) == 0.0 and torch.equal(first["loss"], second["loss"])
    assert float(first["rmse"]) < 1e-6
    first["loss"].backward()
    grads = [p.grad for p in ae.encoder.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_build_model_selects_the_model_type(default_box):
    run_config = {
        "box": default_box.to_dict(),
        "n_samples": 128,
        "z0": 0.0,
        "sigma_x": 1e-3,
        "input_scale": 20.0,
        "rr_range": list(RR_RANGE),
        "encoder": {"channels": [8, 16], "kernel_size": 5, "hidden": 32},
    }
    assert type(build_model(run_config)) is ParameterVAE
    assert type(build_model({**run_config, "model_type": "vae"})) is ParameterVAE
    assert type(build_model({**run_config, "model_type": "ae"})) is ParameterAE


def test_training_reduces_reconstruction_error(default_box):
    torch.manual_seed(0)
    model = _model(default_box)
    rr = _rr(16, seed=4)
    with torch.no_grad():
        u = model.latent.from_box(sample_joint(default_box, 16, torch.Generator().manual_seed(4)).float())
        x = model.decode(u, rr)
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    rmse = []
    for _ in range(200):
        terms = model.loss(x, rr)
        optimiser.zero_grad()
        terms["loss"].backward()
        optimiser.step()
        rmse.append(float(terms["rmse"]))
    assert np.mean(rmse[-10:]) < 0.5 * np.mean(rmse[:10])
