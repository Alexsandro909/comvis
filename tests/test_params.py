import json
import re

from streetchange import Params, Variant, load_params


def test_params_loads_variant_with_defaults_and_ignores_future_keys(tmp_path):
    path = tmp_path / "tuned.json"
    assert load_params(Variant.BASELINE, path) == Params()

    path.write_text(
        json.dumps({"_meta": {"split": "dev"}, "baseline": {"diff_threshold": 41, "future": 5}}),
        encoding="utf-8",
    )
    params = load_params(Variant.BASELINE, path)
    assert params == Params(diff_threshold=41)
    assert load_params(Variant.PLAIN, path) == Params()
    assert Params.from_dict(params.to_dict()) == params
    assert re.fullmatch(r"[0-9a-f]{8}", params.id())
    assert params.id() == Params(diff_threshold=41).id()
    assert params.id() != Params().id()


def test_registration_and_nuisance_params_round_trip():
    params = Params(min_warp_area_ratio=0.7, max_warp_perspective=0.15,
                    registration_sky_mask=False, nuisance_mask=False)
    restored = Params.from_dict(json.loads(json.dumps(params.to_dict())))
    assert restored == params
    assert restored.registration_sky_mask is False
    assert restored.nuisance_mask is False
