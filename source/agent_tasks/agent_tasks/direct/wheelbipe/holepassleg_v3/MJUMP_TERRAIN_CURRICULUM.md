# V3 MJump terrain curriculum

Launcher: `scripts/start_holepassleg_v3_mjump_terrain_curriculum.sh`

The launcher uses the complete V2 vehicle USD through V3's full-vehicle setup and starts with `model_2500_mjump.pt`. The first 1,000-iteration phase loads policy weights only, so the optimizer and local iteration counter start fresh. Each later phase loads both policy and optimizer from the prior phase while restarting that phase's local iteration counter. All phases use 8,192 environments. The percentages below describe separate samplers. Jump is selected at episode reset, while dash and spin are command modes assigned among non-standing environments, so they are not mutually exclusive whole-environment buckets.

| Phase | Task | Sampling and focus |
| --- | --- | --- |
| 0–999 | V2 MJump transfer | 30% jump resets, split into 20% stationary and 10% low-speed moving jumps. Command mode settings are dash 20%, low spin 10%, and mid spin 10% of non-standing command samples. Ordinary velocity tracking receives the remaining command samples. |
| 1,000–1,999 | High-speed turn extension | Command mode settings are dash 20%, low spin 10%, mid spin 10%, and high-speed forward/reverse turn 25% of non-standing command samples. Jump resets remain at 5%. |
| 2,000–2,999 | 17 mm sphere extension | Terrain tiles are 70% flat and 30% 17 mm diameter sphere fields. Spheres are spaced 0.30 m apart. Existing wheel-contact and slip rewards apply. |
| 3,000–3,999 | Split-level balance extension | Terrain tiles are 70% flat and 30% four-quadrant terrain, so the two wheels can occupy different height regions. |
| 4,000–4,999 | Stair extension | Terrain tiles are 70% flat and 30% V14 rotation-rough stairs. |

The terrain phases retain 5% jump resets. Their command sampler keeps dash at 20%, each spin band at 10%, and the remaining regular velocity commands. Existing V2 jump and locomotion reward terms are reused. The terrain extensions change the sampled task or terrain, not the underlying V2 reward map.

Each phase saves `model_999_hpv3.pt` in a distinct TensorBoard run directory. The script passes each saved checkpoint into the next phase and stops if a phase fails to produce its checkpoint.
