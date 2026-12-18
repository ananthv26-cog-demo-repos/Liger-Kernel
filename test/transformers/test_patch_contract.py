import inspect
import runpy
import sys

from inspect import signature
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import transformers

from packaging import version
from transformers import PretrainedConfig
from transformers import PreTrainedModel

MIN_SUPPORTED_TRANSFORMERS_VERSION = version.parse("4.52.0")
if version.parse(transformers.__version__) < MIN_SUPPORTED_TRANSFORMERS_VERSION:
    pytest.skip(
        f"tests require transformers >= {MIN_SUPPORTED_TRANSFORMERS_VERSION}, got {transformers.__version__}",
        allow_module_level=True,
    )

import liger_kernel.transformers as liger_transformers  # noqa: E402

from liger_kernel.transformers import monkey_patch  # noqa: E402
from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN  # noqa: E402
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel  # noqa: E402
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance  # noqa: E402


def test_import_from_root():
    try:
        from liger_kernel.transformers import AutoLigerKernelForCausalLM  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_gemma  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_gemma2  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_gemma4_text  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_glm4  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_glm4v  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_glm4v_moe  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_internvl  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_llama  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_ministral  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_mistral  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_mixtral  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_mllama  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_phi3  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2_5_vl  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2_vl  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_moe  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_next  # noqa: F401
        from liger_kernel.transformers import apply_liger_kernel_to_smollm3  # noqa: F401
    except Exception:
        pytest.fail("Import kernel patch from root fails")


def test_apply_liger_kernel_no_supported_model_type():
    # Test that calling _apply_liger_kernel with an unsupported model type is a no-op
    mock_mistral = Mock()

    with patch.dict(MODEL_TYPE_TO_APPLY_LIGER_FN, {"mistral": mock_mistral}):
        _apply_liger_kernel("foobar")
        MODEL_TYPE_TO_APPLY_LIGER_FN["mistral"].assert_not_called()


def test_apply_liger_kernel_only_supported_model_type_called():
    # Test that liger kernel is applied only to the specified model
    mock_gemma = Mock()
    mock_llama = Mock()
    mock_mistral = Mock()

    with patch.dict(
        MODEL_TYPE_TO_APPLY_LIGER_FN,
        {"gemma": mock_gemma, "llama": mock_llama, "mistral": mock_mistral},
    ):
        _apply_liger_kernel("llama")
        mock_llama.assert_called_once()
        mock_gemma.assert_not_called()
        mock_mistral.assert_not_called()


def test_apply_liger_kernel_only_passes_valid_kwargs():
    # Test that keyword args that are not valid for the apply_liger_* function are not passed
    mock_llama = Mock()

    def dummy_apply_liger_kernal_to_llama(
        rope=False,
        cross_entropy=False,
        fused_linear_cross_entropy=True,
        rms_norm=True,
        swiglu=True,
    ):
        pass

    apply_liger_kernal_to_llama_sig = signature(dummy_apply_liger_kernal_to_llama)

    with patch.dict(MODEL_TYPE_TO_APPLY_LIGER_FN, {"llama": mock_llama}):
        mock_llama.__signature__ = apply_liger_kernal_to_llama_sig
        (
            _apply_liger_kernel(
                "llama",
                rope=False,
                fused_linear_cross_entropy=False,
                cross_entropy=True,
                foobar=True,
                barbaz=False,
            ),
        )
        mock_llama.assert_called_once()
        mock_llama.assert_called_once_with(
            rope=False,
            fused_linear_cross_entropy=False,
            cross_entropy=True,
        )


def test_apply_liger_kernel_to_instance_no_supported_model_type():
    # Test that calling _apply_liger_kernel_to_instance with an unsupported model type is a no-op
    mock_mistral = Mock()
    mock_unknown_model = MagicMock(spec=PreTrainedModel)
    mock_unknown_model.config = {"model_type": "foobar"}

    with patch.dict(MODEL_TYPE_TO_APPLY_LIGER_FN, {"mistral": mock_mistral}):
        _apply_liger_kernel_to_instance(model=mock_unknown_model)
        MODEL_TYPE_TO_APPLY_LIGER_FN["mistral"].assert_not_called()


def test_apply_liger_kernel_to_instance_only_supported_model_type_called():
    # Test that liger kernel is applied only to the specified model
    mock_gemma = Mock()
    mock_llama = Mock()
    mock_mistral = Mock()

    mock_llama_model_instance = MagicMock(spec=PreTrainedModel)
    mock_llama_model_instance.config = MagicMock(spec=PretrainedConfig)
    mock_llama_model_instance.config.model_type = "llama"

    with patch.dict(
        MODEL_TYPE_TO_APPLY_LIGER_FN,
        {"gemma": mock_gemma, "llama": mock_llama, "mistral": mock_mistral},
    ):
        _apply_liger_kernel_to_instance(model=mock_llama_model_instance)
        mock_llama.assert_called_once()
        mock_gemma.assert_not_called()
        mock_mistral.assert_not_called()


def test_apply_liger_kernel_to_instance_only_passes_valid_kwargs():
    # Test that keyword args that are not valid for the apply_liger_* function are not passed
    mock_llama = Mock()

    mock_llama_model_instance = MagicMock(spec=PreTrainedModel)
    mock_llama_model_instance.config = MagicMock(spec=PretrainedConfig)
    mock_llama_model_instance.config.model_type = "llama"

    def dummy_apply_liger_kernel_to_llama(
        rope=False,
        cross_entropy=False,
        fused_linear_cross_entropy=True,
        rms_norm=True,
        swiglu=True,
        model=None,
    ):
        pass

    apply_liger_kernel_to_llama_sig = signature(dummy_apply_liger_kernel_to_llama)

    with patch.dict(MODEL_TYPE_TO_APPLY_LIGER_FN, {"llama": mock_llama}):
        mock_llama.__signature__ = apply_liger_kernel_to_llama_sig
        (
            _apply_liger_kernel_to_instance(
                model=mock_llama_model_instance,
                rope=False,
                fused_linear_cross_entropy=False,
                cross_entropy=True,
                foobar=True,
                barbaz=False,
            ),
        )
        mock_llama.assert_called_once()
        mock_llama.assert_called_once_with(
            model=mock_llama_model_instance,
            rope=False,
            fused_linear_cross_entropy=False,
            cross_entropy=True,
        )


def test_patching_apis_match_auto_mapping():
    # Test that all of the patching APIs present also have a corresponding entry in the auto mapping
    patching_functions = [
        func
        for name, func in inspect.getmembers(monkey_patch, inspect.isfunction)
        if name.startswith("apply_liger_kernel_to_")
    ]

    assert set(patching_functions) == set(MODEL_TYPE_TO_APPLY_LIGER_FN.values())


def test_patching_apis_support_patching_model_instance():
    # Test that all the patching APIs present support passing in
    # model (PreTrainedModel) as an argument indicating that it supports
    # patching post-model creation
    patching_functions = [
        func
        for name, func in inspect.getmembers(monkey_patch, inspect.isfunction)
        if name.startswith("apply_liger_kernel_to_")
    ]

    for func in patching_functions:
        sig = inspect.signature(func)
        # Ensure 'model' is in the parameters
        assert "model" in sig.parameters, (
            f"{func.__name__} does not have 'model' as an argument. All patching methods must support patching an existing model instance."
        )


@pytest.fixture(scope="module")
def patch_api_snapshot():
    return dict(
        line.split(" ", 1)
        for line in Path(__file__).with_name("patch_api_snapshot.txt").read_text(encoding="utf-8").splitlines()
    )


def test_patch_signatures_match_snapshot(patch_api_snapshot):
    prefix = "apply_liger_kernel_to_"
    actual = {
        name.removeprefix(prefix): str(signature(func))
        for name, func in inspect.getmembers(monkey_patch, inspect.isfunction)
        if name.startswith(prefix)
    }
    assert actual == patch_api_snapshot


def test_registry_and_reexports_preserve_identity(patch_api_snapshot):
    prefix = "apply_liger_kernel_to_"
    suffixes = patch_api_snapshot.keys()
    aliases = {
        "llama4_text": "llama4",
        "mllama_text_model": "mllama",
        "qwen2_5_vl_text": "qwen2_5_vl",
        "qwen2_vl_text": "qwen2_vl",
        "qwen3_5_moe_text": "qwen3_5_moe",
        "qwen3_5_text": "qwen3_5",
        "qwen3_vl_moe_text": "qwen3_vl_moe",
        "qwen3_vl_text": "qwen3_vl",
    }
    assert {name for name in liger_transformers.__all__ if name.startswith(prefix)} == {
        prefix + suffix for suffix in suffixes
    }
    expected_registry = {suffix: suffix for suffix in suffixes} | aliases
    assert MODEL_TYPE_TO_APPLY_LIGER_FN.keys() == expected_registry.keys()
    for key, suffix in expected_registry.items():
        name = prefix + suffix
        assert MODEL_TYPE_TO_APPLY_LIGER_FN[key] is getattr(monkey_patch, name), key
        assert getattr(liger_transformers, name) is getattr(monkey_patch, name), name
    assert liger_transformers._apply_liger_kernel is _apply_liger_kernel
    assert liger_transformers._apply_liger_kernel_to_instance is _apply_liger_kernel_to_instance


def test_llama_patch_uses_same_objects_at_old_and_new_paths():
    from liger_kernel.transformers._patches import _common
    from liger_kernel.transformers._patches import llama

    assert MODEL_TYPE_TO_APPLY_LIGER_FN["llama"] is llama.apply_liger_kernel_to_llama
    assert monkey_patch.apply_liger_kernel_to_llama is llama.apply_liger_kernel_to_llama
    assert liger_transformers.apply_liger_kernel_to_llama is llama.apply_liger_kernel_to_llama
    assert monkey_patch.llama_lce_forward is llama.llama_lce_forward
    for name in (
        "_bind_method_to_module",
        "_patch_geglu_module",
        "_patch_layer_norm_module",
        "_patch_rms_norm_module",
        "_patch_swiglu_module",
    ):
        assert getattr(monkey_patch, name) is getattr(_common, name)


def test_mistral_family_patches_use_same_objects_at_old_and_new_paths():
    from liger_kernel.transformers._patches import mistral

    for model_type in ("ministral", "mistral", "mixtral", "pixtral"):
        fn_name = f"apply_liger_kernel_to_{model_type}"
        fn = getattr(mistral, fn_name)
        assert MODEL_TYPE_TO_APPLY_LIGER_FN[model_type] is fn
        assert getattr(monkey_patch, fn_name) is fn
        assert getattr(liger_transformers, fn_name) is fn
    for lce_name in ("ministral_lce_forward", "mistral_lce_forward", "mixtral_lce_forward"):
        assert getattr(monkey_patch, lce_name) is getattr(mistral, lce_name)


def test_gemma_patches_use_same_objects_at_old_and_new_paths():
    from liger_kernel.transformers._patches import gemma

    for model_type in ("gemma", "gemma2", "gemma3", "gemma3_text", "gemma4", "gemma4_text", "paligemma"):
        name = f"apply_liger_kernel_to_{model_type}"
        patch = getattr(gemma, name)
        assert MODEL_TYPE_TO_APPLY_LIGER_FN[model_type] is patch
        assert getattr(monkey_patch, name) is patch
        assert getattr(liger_transformers, name) is patch

    for name in ("gemma_lce_forward", "gemma2_lce_forward", "LigerGEGLUMLPForGemma4"):
        assert getattr(monkey_patch, name) is getattr(gemma, name)


def test_patch_and_auto_model_exports_are_lazy():
    from liger_kernel.transformers.auto_model import AutoLigerKernelForCausalLM

    with patch.dict(
        sys.modules,
        {"liger_kernel.transformers.monkey_patch": None, "liger_kernel.transformers.auto_model": None},
    ):
        initializer = runpy.run_path(liger_transformers.__file__)

    assert "apply_liger_kernel_to_llama" not in initializer
    assert "AutoLigerKernelForCausalLM" not in initializer
    assert initializer["__getattr__"]("apply_liger_kernel_to_llama") is monkey_patch.apply_liger_kernel_to_llama
    assert initializer["__getattr__"]("AutoLigerKernelForCausalLM") is AutoLigerKernelForCausalLM


def test_patch_exports_require_transformers():
    with patch.dict(sys.modules, {"transformers": None}):
        initializer = runpy.run_path(liger_transformers.__file__)
        assert not initializer["is_transformers_available"]()
        assert "LigerRMSNorm" in initializer["__all__"]
        assert "apply_liger_kernel_to_llama" not in initializer["__all__"]
        with pytest.raises(ImportError, match="requires the 'transformers' library"):
            initializer["__getattr__"]("apply_liger_kernel_to_llama")
