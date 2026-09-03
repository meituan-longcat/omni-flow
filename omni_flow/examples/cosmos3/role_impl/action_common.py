"""Cosmos3 embodiment and action-layout constants."""

EMBODIMENT_DOMAIN_IDS = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,
    "galbot": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "agibot_gear_gripper": 15,
    "agibot_gear_gripper_ext": 15,
    "fractal": 20,
}


def resolve_domain_id(value, *, domain_id=None) -> int:
    if domain_id is not None:
        result = int(domain_id)
    else:
        key = str(value or "").strip().lower()
        if key not in EMBODIMENT_DOMAIN_IDS:
            raise ValueError(
                f"unknown Cosmos3 domain_name={value!r}; expected one of "
                f"{sorted(EMBODIMENT_DOMAIN_IDS)} or an explicit domain_id"
            )
        result = EMBODIMENT_DOMAIN_IDS[key]
    if not 0 <= result < 32:
        raise ValueError(f"Cosmos3 domain_id must be in [0,31], got {result}")
    return result


__all__ = ["EMBODIMENT_DOMAIN_IDS", "resolve_domain_id"]
