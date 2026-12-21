"""Device frame transform with adjacent velocity and rotation lanes."""

import ttml
import ttnn

from . import resident_heading, resident_ops as d, resident_product as product


def assemble(matrix, sources):
    fields = (*matrix, *sources)
    raw = tuple(map(d.raw, fields))
    first = raw[0]
    rows = first.shape[2]
    if (rows < 1024 or rows % 32 or tuple(first.shape) != (1, 1, rows, 1)
            or first.device().arch() != ttnn.Arch.BLACKHOLE or not product.supported(fields)
            or any(v.shape != first.shape or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG for v in raw)):
        return None

    def run(values, widths, reverse):
        shape = tuple((1, 1, rows, w) for w in widths)
        return resident_heading.run_tiles(values, len(widths), "resident_observation_frame.cpp",
                                          (int(reverse),), full_dest=True, split_faces=True, output_shapes=shape)

    values = run(raw, (3, 3, 6), False)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in fields):
        return tuple(map(d.leaf, values))
    outputs = tuple(map(ttml.autograd.create_tensor, values))

    def backward():
        incoming = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                         for output, value in zip(outputs, values, strict=True))
        incoming = tuple(g if g.memory_config() == ttnn.DRAM_MEMORY_CONFIG else
                         ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG) for g in incoming)
        gradient = run(incoming, (1,) * 12, True)
        left, right = raw[:9], raw[9:]
        if any(field.get_requires_grad() for field in matrix):
            product.product_adjoint(matrix, gradient, product.transpose(right, 3, 4), 3, 4, 3)
        cols = [i for i in range(4) if any(sources[r * 4 + i].get_requires_grad() for r in range(3))]
        if cols:
            selected = tuple(r * 4 + i for r in range(3) for i in cols)
            product.product_adjoint(tuple(sources[i] for i in selected), product.transpose(left, 3, 3),
                                    tuple(gradient[i] for i in selected), 3, 3, len(cols))

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in outputs:
        output.set_node(node)
    return outputs
