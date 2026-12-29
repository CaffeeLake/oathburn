# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""Output projections that are wrapped in a custom module."""

import unittest
from typing import cast

from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from torch.nn import Linear, Module, ModuleList
from transformers import PretrainedConfig, PreTrainedModel

from oathburn.config import Settings
from oathburn.model import Model


class GatedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = Linear(4, 8, bias=False)
        self.linear = Linear(8, 4, bias=False)


class NestedOutputProjection(Module):
    def __init__(self):
        super().__init__()
        self.linear = GatedOutputProjection()


class OutputProjectionWithoutWeight(Module):
    pass


class Layer(Module):
    def __init__(self, o_proj: Module):
        super().__init__()
        self.self_attn = Module()
        self.self_attn.o_proj = o_proj


class TinyConfig(PretrainedConfig):
    model_type = "wrapped-output-projection-test"
    hidden_size = 4


class TinyModel(PreTrainedModel):
    config_class = TinyConfig

    def __init__(self, config: TinyConfig, o_proj: Module):
        super().__init__(config)
        self.model = Module()
        self.model.layers = ModuleList([Layer(o_proj)])


def make_model(o_proj: Module) -> Model:
    model = Model.__new__(Model)
    model.settings = Settings.model_construct(model="test/model")
    model.model = TinyModel(TinyConfig(), o_proj)
    return model


class OutputProjectionSelectionTests(unittest.TestCase):
    def test_resolves_gated_output_projection(self) -> None:
        projection = GatedOutputProjection()

        modules = make_model(projection).get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection.linear]})

    def test_resolves_nested_output_projection(self) -> None:
        projection = NestedOutputProjection()

        modules = make_model(projection).get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection.linear.linear]})

    def test_resolves_the_same_projection_once_peft_has_wrapped_it(self) -> None:
        model = make_model(GatedOutputProjection())
        model.model = get_peft_model(
            model.model,
            LoraConfig(r=2, target_modules=["model.layers.0.self_attn.o_proj.linear"]),
        )

        (module,) = model.get_layer_modules(0)["attn.o_proj"]

        self.assertIsInstance(module, BaseTunerLayer)
        weight = cast(Linear, module.base_layer).weight
        self.assertEqual(weight.shape, (4, 8))

    def test_rejects_output_projection_without_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "2D weight matrix"):
            make_model(OutputProjectionWithoutWeight()).get_layer_modules(0)

    def test_keeps_linear_output_projection(self) -> None:
        projection = Linear(4, 4)

        modules = make_model(projection).get_layer_modules(0)

        self.assertEqual(modules, {"attn.o_proj": [projection]})


if __name__ == "__main__":
    unittest.main()
