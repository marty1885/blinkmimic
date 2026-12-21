import os

import torch
import ttnn

from blinkmimic import resident_ops as d
from blinkmimic.resident_model import mm, upload
from blinkmimic.resident_rotation import rodrigues

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
rng = torch.Generator().manual_seed(173)
rows = 1280
angle = torch.randn((rows, 3), generator=rng)
angle[:128] *= 1e-6
angle[128:256] *= 0.05
angle[768:] *= 4.0
angle.requires_grad_()
coeff = torch.randn((rows, 9), generator=rng)
x, y, z = angle.unbind(-1)
q = angle.square().sum(-1)
theta = (q + 1e-12).sqrt()
a = theta.sin() / theta
b = 0.5 * ((theta * .5).sin() / (theta * .5)).square()
diag = 1.0 - q * b
rot = torch.stack((diag+b*x*x, b*x*y-a*z, b*x*z+a*y,
                   b*x*y+a*z, diag+b*y*y, b*y*z-a*x,
                   b*x*z-a*y, b*y*z+a*x, diag+b*z*z), dim=-1)
(rot * coeff).sum().backward()

try:
    os.environ["BLINKMIMIC_FUSED_RODRIGUES"] = "1"
    os.environ["BLINKMIMIC_FUSED_RODRIGUES_ADJOINT"] = "1"
    v = upload(angle.detach().numpy(), trainable=True)
    result = d.cat(*rodrigues(v))
    d.sum_dim(d.mul(result, upload(coeff.numpy())), [2, 3]).backward()
    for expect, value, label, atol in ((rot.detach(), d.raw(result), "output", 1e-5),
                                       (angle.grad, v.get_grad(), "adjoint", 2e-5)):
        actual = ttnn.to_torch(value).reshape_as(expect)
        error = (actual - expect).abs()
        print(label, "max", float(error.max()), "relative L2", float(error.norm()/expect.norm()), flush=True)
        torch.testing.assert_close(actual, expect, rtol=1e-4, atol=atol)
    ctx.reset_graph()

    state = torch.randn((rows, 3, 3), generator=rng)
    baseline_vector = upload(angle.detach().numpy(), trainable=True)
    baseline_matrix = tuple(upload(col.numpy(), trainable=True) for col in state.flatten(1).split(1, dim=1))
    baseline = d.cat(*mm(baseline_matrix, rodrigues(baseline_vector)))
    d.sum_dim(d.mul(baseline, upload(coeff.numpy())), [2, 3]).backward()
    reference = (d.raw(baseline), baseline_vector.get_grad(), *(col.get_grad() for col in baseline_matrix))

    ctx.reset_graph()
    placed_vector = upload(angle.detach().numpy(), trainable=True)
    placed_matrix = tuple(upload(col.numpy(), trainable=True) for col in state.flatten(1).split(1, dim=1))
    placed = d.cat(*rodrigues(placed_vector, placed_matrix))
    d.sum_dim(d.mul(placed, upload(coeff.numpy())), [2, 3]).backward()
    actual = (d.raw(placed), placed_vector.get_grad(), *(col.get_grad() for col in placed_matrix))
    sfpi = os.environ.get("BLINKMIMIC_ROTATION_FACE_MATH") == "1"
    tolerance = 2e-6 if sfpi else 0.0
    errors = []
    for expected, value in zip(reference, actual, strict=True):
        result, reference_value = ttnn.to_torch(value), ttnn.to_torch(expected)
        torch.testing.assert_close(result, reference_value, rtol=tolerance, atol=tolerance)
        errors.append(float((result - reference_value).abs().max()))
    print("placed composition and input adjoints max errors",
          {"forward": errors[0], "angle": errors[1], "matrix": max(errors[2:])}, flush=True)

finally:
    ctx.reset_graph()
    ctx.close_device()
