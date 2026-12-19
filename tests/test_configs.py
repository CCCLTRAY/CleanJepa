"""Tests for typed dataclass configs, YAML/JSON/CLI overrides, and component registries."""

from __future__ import annotations

import builtins
import importlib
from pathlib import Path

import pytest
import torch
from torch import nn

from cleanjepa.configs import (
    EncoderConfig,
    ObjectiveConfig,
    PredictorConfig,
    TrainConfig,
    WorldModelConfig,
    apply_overrides,
    config_mismatches,
    from_dict,
    load_config,
    parse_config_cli,
    save_config,
    to_dict,
)
from cleanjepa.models import (
    ENCODERS,
    PREDICTORS,
    ACPredictor,
    ARPredictor,
    MaskedPredictor,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    build_encoder,
    build_predictor,
    list_encoders,
    list_predictors,
    register_encoder,
    register_predictor,
)
from cleanjepa.regularizers import (
    OBJECTIVES,
    SADL,
    DSReg,
    EMAEncoder,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    build_objective,
    list_objectives,
    register_objective,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_dict_round_trip():
    cfg = TrainConfig(epochs=25, save_dir="runs/custom", resume="runs/custom/epoch_5.pt")
    cfg.encoder.embed_dim = 384
    cfg.encoder.extra = {"rope": True, "registers": 4}
    cfg.masking.target_scale = (0.1, 0.25)
    cfg.optim.betas = (0.9, 0.98)

    raw = to_dict(cfg)
    assert isinstance(raw["masking"]["target_scale"], list)
    rebuilt = from_dict(TrainConfig, raw)
    assert rebuilt == cfg
    assert isinstance(rebuilt.masking.target_scale, tuple)
    assert isinstance(rebuilt.optim.betas, tuple)


def test_config_json_and_yaml_round_trip(tmp_path: Path):
    cfg = TrainConfig(epochs=12, keep_last=3)
    cfg.objective.name = "sigreg"
    cfg.objective.knots = 17
    cfg.system.amp = "bf16"
    cfg.system.compile = True

    for ext in (".json", ".yaml"):
        path = save_config(cfg, tmp_path / f"run{ext}")
        loaded = load_config(TrainConfig, path)
        assert loaded == cfg


def test_starter_yaml_presets_load_and_build():
    # World-model presets (wm_*, hjepa_*, sage_*) use dedicated world-model schemas and tests.
    preset_paths = sorted(
        p for p in (REPO_ROOT / "configs").glob("*.yaml") if not p.name.startswith(("wm_", "hjepa_", "sage_"))
    )
    assert len(preset_paths) >= 3

    for path in preset_paths:
        cfg = load_config(TrainConfig, path)
        # Shrink depth/dims only for fast CPU instantiation check while exercising the real preset names.
        cfg.encoder.img_size = 16
        cfg.encoder.patch_size = 8
        cfg.encoder.embed_dim = 16
        cfg.encoder.depth = 1
        cfg.encoder.heads = 2
        cfg.encoder.num_frames = 4
        cfg.encoder.tubelet_size = 2
        enc = build_encoder(cfg.encoder)

        cfg.predictor.embed_dim = 16
        cfg.predictor.pred_dim = 16
        cfg.predictor.depth = 1
        cfg.predictor.heads = 2
        cfg.predictor.num_tokens = 8 if cfg.encoder.name == "video_vit" else 4
        pred = build_predictor(cfg.predictor)
        assert isinstance(pred, nn.Module)

        obj = build_objective(cfg.objective, online_encoder=enc)
        assert isinstance(obj, nn.Module)


def test_config_rejects_unknown_keys(tmp_path: Path):
    with pytest.raises(ValueError, match="optim.lrr"):
        from_dict(TrainConfig, {"optim": {"lrr": 1e-3}})

    with pytest.raises(ValueError, match="bogus_root"):
        from_dict(TrainConfig, {"bogus_root": 1})

    with pytest.raises(ValueError, match="encoder.unknown_knob"):
        apply_overrides(TrainConfig(), ["encoder.unknown_knob=5"])

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"system": {"ampx": "bf16"}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="system.ampx"):
        load_config(TrainConfig, bad_json)


def test_parse_config_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    base = save_config(TrainConfig(epochs=50), tmp_path / "base.json")
    cfg = parse_config_cli(
        TrainConfig,
        [
            "--config",
            str(base),
            "--optim.lr",
            "3e-4",
            "--optim.weight-decay=0.02",
            "--system.compile",
            "--masking.target_scale",
            "0.1,0.25",
            "--resume",
            "null",
            "--set",
            "encoder.extra.custom=42",
        ],
    )
    assert cfg.epochs == 50
    assert cfg.optim.lr == pytest.approx(3e-4)
    assert cfg.optim.weight_decay == pytest.approx(0.02)
    assert cfg.system.compile is True
    assert cfg.masking.target_scale == (0.1, 0.25)
    assert cfg.resume is None
    assert cfg.encoder.extra == {"custom": 42}

    cfg_off = parse_config_cli(TrainConfig, ["--config", str(base), "--no-system.compile"])
    assert cfg_off.system.compile is False

    with pytest.raises(SystemExit) as exc_info:
        parse_config_cli(TrainConfig, ["--help"])
    assert exc_info.value.code == 0
    assert "--optim.lr" in capsys.readouterr().out


def test_config_mismatches():
    saved = to_dict(TrainConfig(epochs=20, save_dir="runs/a"))
    current = TrainConfig(epochs=20, save_dir="runs/b", resume="runs/a/epoch_5.pt")
    current.system.compile = True

    assert config_mismatches(saved, current, ignore={"save_dir", "resume", "system.compile"}) == {}

    current.optim.lr = 5e-4
    diffs = config_mismatches(saved, current, ignore={"save_dir", "resume", "system.compile"})
    assert diffs == {"optim.lr": (1e-3, 5e-4)}


def test_config_mismatches_empty_mapping_with_ignored_keys():
    base = TrainConfig(epochs=20)
    with_extra = apply_overrides(base, ["encoder.extra.grad_checkpointing=true"])
    ignore = {"encoder.extra.grad_checkpointing"}

    assert config_mismatches(to_dict(base), with_extra, ignore=ignore) == {}
    assert config_mismatches(to_dict(with_extra), base, ignore=ignore) == {}

    changed = apply_overrides(base, ["encoder.extra.pos_embed_type=rope"])
    assert config_mismatches(to_dict(base), changed, ignore=ignore) == {
        "encoder.extra.pos_embed_type": (None, "rope")
    }
    assert config_mismatches({"encoder": {"extra": {}}}, {"encoder": {"extra": None}}) == {
        "encoder.extra": ({}, None)
    }


def test_yaml_missing_gives_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yaml_path = tmp_path / "sample.yaml"
    yaml_path.write_text("epochs: 5\n", encoding="utf-8")

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("No module named 'yaml'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="PyYAML"):
        load_config(TrainConfig, yaml_path)

    # JSON remains usable with only the Python standard library.
    json_path = save_config(TrainConfig(epochs=7), tmp_path / "sample.json")
    assert load_config(TrainConfig, json_path).epochs == 7


def test_encoder_registry_typed_and_legacy(monkeypatch: pytest.MonkeyPatch):
    assert {"vit", "video_vit", "dinov2"}.issubset(set(list_encoders()))

    vit_from_cfg = build_encoder(EncoderConfig(name="vit", img_size=16, patch_size=4, embed_dim=16, depth=1, heads=2))
    assert isinstance(vit_from_cfg, ViTEncoder)

    vit_from_legacy = build_encoder({"encoder": "vit", "img_size": 16, "patch_size": 4, "embed_dim": 16, "enc_depth": 1, "enc_heads": 2})
    assert isinstance(vit_from_legacy, ViTEncoder)

    vid = build_encoder(
        EncoderConfig(name="video_vit", num_frames=4, tubelet_size=2, img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    )
    assert isinstance(vid, VideoViTEncoder)
    assert vid.num_tokens == 8

    monkeypatch.setattr("cleanjepa.models.encoders.ENCODERS", dict(ENCODERS))
    register_encoder("dummy-enc", lambda cfg: nn.Linear(int(cfg["embed_dim"]), int(cfg["embed_dim"])))
    assert isinstance(build_encoder(EncoderConfig(name="dummy-enc", embed_dim=8)), nn.Linear)
    with pytest.raises(ValueError, match="already registered"):
        register_encoder("dummy-enc", lambda cfg: nn.Identity())


def test_predictor_registry(monkeypatch: pytest.MonkeyPatch):
    assert {"masked", "ar", "token", "ac"}.issubset(set(list_predictors()))

    p_masked = build_predictor(PredictorConfig(name="masked", num_tokens=16, embed_dim=16, pred_dim=16, depth=1, heads=2))
    assert isinstance(p_masked, MaskedPredictor)

    p_ar = build_predictor(PredictorConfig(name="ar", history_size=3, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=32))
    assert isinstance(p_ar, ARPredictor)

    p_tok = build_predictor(
        PredictorConfig(name="token", history_size=3, num_tokens=4, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=32, factorized=True)
    )
    assert isinstance(p_tok, TokenPredictor)
    assert p_tok.factorized is True

    p_ac = build_predictor(
        PredictorConfig(name="ac", embed_dim=16, action_dim=4, grid_size=2, state_dim=2, pred_dim=12, depth=1, heads=2)
    )
    assert isinstance(p_ac, ACPredictor)
    assert p_ac.state_dim == 2

    with pytest.raises(ValueError, match="Unknown predictor"):
        build_predictor({"predictor": "nonexistent"})

    monkeypatch.setattr("cleanjepa.models.predictors.PREDICTORS", dict(PREDICTORS))
    register_predictor("dummy-pred", lambda cfg: nn.Identity())
    assert isinstance(build_predictor({"predictor": "dummy-pred"}), nn.Identity)
    with pytest.raises(ValueError, match="already registered"):
        register_predictor("dummy-pred", lambda cfg: nn.Identity())


def test_objective_registry(monkeypatch: pytest.MonkeyPatch):
    assert {"sigreg", "rdmreg", "vicreg", "visreg", "svreg", "dsreg", "sadl", "ema"}.issubset(set(list_objectives()))

    assert isinstance(build_objective(ObjectiveConfig(name="sigreg", num_proj=32)), SIGReg)
    assert isinstance(build_objective(ObjectiveConfig(name="rdmreg", p=2.0, num_proj=32)), RDMReg)
    assert isinstance(build_objective(ObjectiveConfig(name="vicreg", std_weight=10.0)), VICReg)
    assert isinstance(build_objective(ObjectiveConfig(name="dsreg", dim=8)), DSReg)
    visreg = build_objective(ObjectiveConfig(name="visreg", num_proj=64, extra={"shape_weight": 2.0, "eps": 0.0}))
    assert isinstance(visreg, VISReg)
    assert (visreg.num_proj, visreg.shape_weight, visreg.scale_weight, visreg.eps) == (64, 2.0, 1.0, 0.0)
    assert build_objective({"objective": "visreg"}).num_proj == 2048
    svreg = build_objective(ObjectiveConfig(name="svreg", num_proj=64, extra={"correction": 0, "pool_time": True}))
    assert isinstance(svreg, SVReg)
    assert (svreg.num_proj, svreg.correction, svreg.pool_time, svreg.eps, svreg.target_std) == (64, 0, True, 1e-4, 1.0)
    assert build_objective({"objective": "svreg"}).num_proj == 1024
    assert isinstance(build_objective({"objective": "sadl", "output_regularizer": {"objective": "sigreg", "num_proj": 16}}), SADL)

    with pytest.raises(ValueError, match="online_encoder"):
        build_objective(ObjectiveConfig(name="ema"))

    tiny_enc = nn.Linear(4, 4)
    ema = build_objective(ObjectiveConfig(name="ema"), online_encoder=tiny_enc)
    assert isinstance(ema, EMAEncoder)
    assert torch.equal(next(ema.target.parameters()), next(tiny_enc.parameters()))

    monkeypatch.setattr("cleanjepa.regularizers.registry.OBJECTIVES", dict(OBJECTIVES))
    register_objective("dummy-obj", lambda cfg: nn.Identity())
    assert isinstance(build_objective({"objective": "dummy-obj"}), nn.Identity)
    with pytest.raises(ValueError, match="already registered"):
        register_objective("dummy-obj", lambda cfg: nn.Identity())


def test_configs_package_does_not_import_torch():
    mod = importlib.import_module("cleanjepa.configs.io")
    assert "torch" not in mod.__dict__


def test_wm_config_round_trip(tmp_path: Path):
    cfg = WorldModelConfig(epochs=3, save_dir="runs/wm")
    cfg.encoder.embed_dim = 64
    cfg.encoder.modules = ["plugin"]
    cfg.objective.name = "rdmreg"
    cfg.objective.weight = 0.5
    cfg.data.path = "toy.h5"
    cfg.intact.enabled = True
    cfg.splitjepa.enabled = True
    cfg.splitjepa.invariant = 16

    raw = to_dict(cfg)
    assert raw["objective"]["weight"] == 0.5
    assert from_dict(WorldModelConfig, raw) == cfg
    for ext in (".json", ".yaml"):
        path = save_config(cfg, tmp_path / f"wm{ext}")
        assert load_config(WorldModelConfig, path) == cfg


def test_wm_yaml_presets():
    paths = sorted((REPO_ROOT / "configs").glob("wm_*.yaml"))
    assert {path.name for path in paths} == {
        "wm_dinowm.yaml", "wm_frozen_eyes.yaml", "wm_lewm.yaml", "wm_lpwm.yaml",
        "wm_splitjepa.yaml", "wm_vicreg.yaml",
    }  # fmt: skip
    cfg = {path.name: load_config(WorldModelConfig, path) for path in paths}
    for preset in cfg.values():
        assert preset.data.path == ""  # The dataset is machine-specific and stays a CLI override.
        assert preset.epochs > 0 and preset.save_dir.startswith("runs/")

    lewm = cfg["wm_lewm.yaml"]
    assert (lewm.model.rep, lewm.model.head, lewm.objective.name) == ("cls", "direct", "sigreg")
    assert lewm.objective.weight == 0.09
    lpwm = cfg["wm_lpwm.yaml"]
    assert (lpwm.objective.name, lpwm.objective.weight, lpwm.objective.rdm_p, lpwm.objective.rdm_mu) == (
        "rdmreg", 0.5, 1.0, 0.0,
    )  # fmt: skip
    dinowm = cfg["wm_dinowm.yaml"]
    assert (dinowm.encoder.name, dinowm.encoder.embed_dim, dinowm.model.rep) == ("dinov2", 384, "patches")
    assert dinowm.model.pool == 1 and dinowm.model.no_projector
    assert (dinowm.objective.name, dinowm.objective.weight) == ("none", 0.0)
    vicreg = cfg["wm_vicreg.yaml"]
    assert (vicreg.objective.name, vicreg.objective.weight) == ("vicreg", 0.09)
    assert vicreg.objective.vicreg_std_correction == 1
    splitjepa = cfg["wm_splitjepa.yaml"]
    assert (splitjepa.objective.name, splitjepa.objective.weight) == ("vicreg", 0.04)
    assert splitjepa.splitjepa.enabled and splitjepa.splitjepa.invariant is None
    frozen = cfg["wm_frozen_eyes.yaml"]
    assert frozen.encoder.name == "dinov2" and frozen.model.state_dim == 192
    assert frozen.model.frozen_eyes and frozen.model.frozen_readout == "grid"
    assert frozen.model.frozen_grid == 2 and frozen.model.predictor_head == "linear"
    assert frozen.model.rollout_steps == 5


def test_wm_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="model.bogus"):
        from_dict(WorldModelConfig, {"model": {"bogus": 1}})
    with pytest.raises(ValueError, match="bogus_root"):
        from_dict(WorldModelConfig, {"bogus_root": 1})


def test_set_values_is_typed_and_does_not_mutate(tmp_path: Path):
    from cleanjepa.configs import load_config_mapping, set_values

    cfg = WorldModelConfig()
    updated = set_values(cfg, {"model.no_projector": True, "objective.weight": 0.25})
    assert updated.model.no_projector and updated.objective.weight == 0.25
    assert not cfg.model.no_projector and cfg.objective.weight is None

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_config_mapping(empty) == {}
    invalid = tmp_path / "list.yaml"
    invalid.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_config_mapping(invalid)
