"""Functional test of the AquaWatch prototype."""
from change_detection import analyse_change
from water_detection import WaterDetector, METHODS
from water_index import ndwi, ndwi_rgb, land_signal, area_hectares, clean_mask, index_to_mask
from unet_model import UNet, build_unet, load_checkpoint
import synthetic
from synthetic import make_scene, write_demo_scenes

print("All modules import successfully")

# Quick functional test: generate synthetic scenes and run detection
img_before, mask_before = make_scene(seed=7, size=128, shrink=0.0)
img_after, mask_after = make_scene(seed=7, size=128, shrink=0.35, intrusion=True)
print(f"Synthetic scenes generated: before {img_before.shape}, after {img_after.shape}")

detector = WaterDetector(checkpoint_path=None)
mask_b, info_b = detector.mask(img_before, method="index", threshold=0.05, min_area_px=32)
mask_a, info_a = detector.mask(img_after, method="index", threshold=0.05, min_area_px=32)
print(f"Before mask: {info_b['method']}, water fraction: {info_b['water_fraction']:.3f}")
print(f"After mask: {info_a['method']}, water fraction: {info_a['water_fraction']:.3f}")

result = analyse_change(mask_b, mask_a, after_rgb=img_after, m2_per_px=100.0, min_zone_px=50)
print(f"Change stats: lost={result['stats']['lost_ha']:.3f} ha, gained={result['stats']['gained_ha']:.3f} ha, candidates={result['stats']['candidate_count']}")
print(f"Change map shape: {result['change_map'].shape}, overlay shape: {result['overlay'].shape if result['overlay'] is not None else None}")
print("Full functional test PASSED")
