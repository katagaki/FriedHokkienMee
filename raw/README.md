# Singapore Hokkien mee

Open wet_noodles.blend for the settled serving, market.blend for the base scene, or spill.blend for the baked pour onto the tray (frames 0–60 at 30 fps). The Blender scenes retain the procedural shaders. The USDZ contains the static 279 mm dish alone with simplified geometry and portable materials.

Run `python3 export.py` with Blender's bpy 5.0.1 and NumPy to regenerate the USDZ in the parent folder. The script only modifies the scene in memory.

To rebuild the simulation from the included market.blend and sim_cache.npz on macOS, use `PYTHON=python3 sh rebuild.sh` with clang++, bpy, NumPy, SciPy and scikit-image. This overwrites the caches, baked scenes and USDZ. Run `python3 verify_bake.py` to check the baked pour against the simulation. The control folder holds the stationary-plate comparison for stability.py.

The moving plate follows a prescribed trajectory. The solver models wet strand friction, short-range adhesion, mobile stock and shear-thinning sambal. The film pass estimates drainage along the strands. Small garnish pieces follow nearby samples.
