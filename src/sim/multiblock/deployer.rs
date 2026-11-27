// Multiblock Blueprint Deployer (`src/sim/multiblock/deployer.rs`):
//   • Deploys the `3x3x4` Hollow-Core Primitive Blast Furnace when placing
//     `BLAST_FURNACE_BLUEPRINT` (`BlockId = 51`) at `pos` with horizontal `facing`.
//   • Scans all `3x3x4 = 36` voxel cells of the target bounding box before placing anything:
//       - Allowed blocks: ONLY `AIR` or cross-mesh foliage (`is_cross_foliage`, e.g. `TALL_GRASS`, `ROSE`, `DANDELION`, `DEAD_BUSH`).
//       - If any solid/fluid/machine obstacle is found at `(x, y, z)`, aborts deployment, preserves the
//         blueprint item in the player's hotbar, and returns `DeployResult::Blocked` with the exact
//         obstacle coordinates and block name for the red HUD chat alert:
//         `"[Помилка] Недостатньо місця для доменної печі! Перешкода на [X, Y, Z] ({BlockName})"`
//       - If the entire `3x3x4` volume is clear, returns the list of `(world_pos, block_id, facing)` edits
//         to assemble the Firebrick floor, hollow rings, open top chimney, and front `BLAST_FURNACE_CONTROLLER`,
//         emitting the green HUD chat alert:
//         `"[Система] Доменну піч успішно зібрано та активовано!"`

use glam::IVec3;

use crate::sim::multiblock::{
    primitive_blast_furnace_pattern, BlockRequirement, MultiblockPattern,
};
use crate::voxel::chunk::{
    base_block_id, block_name, is_cross_foliage, BlockId, AIR, BLAST_FURNACE_CONTROLLER, FIREBRICK,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeployResult {
    /// Structure can be deployed: contains `(controller_pos, Vec<(world_pos, block_id, facing)>)`.
    Ready {
        controller_pos: IVec3,
        placements: Vec<(IVec3, BlockId, u8)>,
    },
    /// Deployment blocked by an obstacle at `obstacle_pos` with `obstacle_id`.
    Blocked {
        obstacle_pos: IVec3,
        obstacle_id: BlockId,
        chat_message: String,
    },
}

/// True if `id` is allowed to be overwritten by the Multiblock Blueprint Deployer (`Air` or `TallGrass`/foliage).
#[inline]
pub fn is_replaceable_for_blueprint(id: BlockId) -> bool {
    let base = base_block_id(id);
    base == AIR || is_cross_foliage(base)
}

/// Plans and validates a `3x3x4` Primitive Blast Furnace deployment rooted at `place_pos`
/// (the cell on top of the ground clicked by the player) with horizontal `facing` (`0..=3`).
///
/// The bottom `3x3` Firebrick floor (`layer y = 0`) is placed at `place_pos.y`, and the
/// `BlastFurnaceController` (`layer y = 1`, front-center) is placed at `place_pos + IVec3::Y`
/// facing the player.
pub fn plan_blast_furnace_deployment<F: Fn(IVec3) -> BlockId>(
    place_pos: IVec3,
    facing: u8,
    get_block: F,
) -> DeployResult {
    let pattern = primitive_blast_furnace_pattern();
    // Place Layer 0 (`y = 0`) at `place_pos.y` so the controller (`controller_offset.y == 1`)
    // sits at `place_pos + IVec3::Y` right above the front-center floor brick.
    let controller_pos = place_pos + IVec3::Y;
    let mut placements = Vec::with_capacity(36);

    for (y, layer) in pattern.layers.iter().enumerate() {
        for (z, row) in layer.iter().enumerate() {
            for (x, ch) in row.chars().enumerate() {
                let Some(&req) = pattern.legend.get(&ch) else {
                    continue;
                };
                let rel = IVec3::new(x as i32, y as i32, z as i32) - pattern.controller_offset;
                let world_pos = controller_pos + MultiblockPattern::rotate_offset(rel, facing);

                let existing = get_block(world_pos);
                if !is_replaceable_for_blueprint(existing) {
                    let msg = format!(
                        "[Помилка] Недостатньо місця для доменної печі! Перешкода на [{}, {}, {}] ({})",
                        world_pos.x,
                        world_pos.y,
                        world_pos.z,
                        block_name(existing)
                    );
                    return DeployResult::Blocked {
                        obstacle_pos: world_pos,
                        obstacle_id: base_block_id(existing),
                        chat_message: msg,
                    };
                }

                let target_block = match req {
                    BlockRequirement::Exact(id) => id,
                    BlockRequirement::Air | BlockRequirement::Any => AIR,
                };
                let block_facing = if target_block == BLAST_FURNACE_CONTROLLER {
                    facing & 0x03
                } else {
                    0
                };
                placements.push((world_pos, target_block, block_facing));
            }
        }
    }

    // Ensure the controller is placed last after all Firebricks so `refresh_multiblocks` sees a complete tower
    placements.sort_by_key(|&(_, id, _)| {
        if id == BLAST_FURNACE_CONTROLLER {
            2
        } else if id == FIREBRICK {
            1
        } else {
            0
        }
    });

    DeployResult::Ready {
        controller_pos,
        placements,
    }
}

pub const DEPLOY_SUCCESS_MESSAGE: &str =
    "[Система] Доменну піч успішно зібрано та активовано!";

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use crate::sim::multiblock::PrimitiveBlastFurnace;
    use crate::voxel::chunk::{STONE, TALL_GRASS};

    #[test]
    fn blueprint_deployer_rejects_obstacle_and_assembles_when_clear_or_foliage() {
        let mut world: HashMap<IVec3, BlockId> = HashMap::new();
        let place_pos = IVec3::new(10, 5, 10);
        let facing = 2; // South (+Z)

        // 1. Place a TallGrass inside the 3x3x4 area -> allowed!
        world.insert(IVec3::new(10, 5, 10), TALL_GRASS);
        // 2. Place a solid Stone obstacle inside the 3x3x4 area -> must block!
        let obstacle = IVec3::new(10, 6, 9);
        world.insert(obstacle, STONE);

        let blocked = plan_blast_furnace_deployment(place_pos, facing, |p| {
            world.get(&p).copied().unwrap_or(AIR)
        });
        match blocked {
            DeployResult::Blocked {
                obstacle_pos,
                obstacle_id,
                chat_message,
            } => {
                assert_eq!(obstacle_pos, obstacle);
                assert_eq!(obstacle_id, STONE);
                assert!(chat_message.contains("[10, 6, 9] (Stone)"));
            }
            _ => panic!("Expected deployment to be blocked by Stone at [10, 6, 9]"),
        }

        // 3. Remove the Stone obstacle -> deployment must succeed and form a valid PrimitiveBlastFurnace!
        world.remove(&obstacle);
        let ready = plan_blast_furnace_deployment(place_pos, facing, |p| {
            world.get(&p).copied().unwrap_or(AIR)
        });
        match ready {
            DeployResult::Ready {
                controller_pos,
                placements,
            } => {
                assert_eq!(placements.len(), 36);
                for (p, id, _) in placements {
                    world.insert(p, id);
                }
                let bf = PrimitiveBlastFurnace::default();
                assert!(bf.check_structure(controller_pos, facing, |p| {
                    world.get(&p).copied().unwrap_or(AIR)
                }));
            }
            _ => panic!("Expected deployment to succeed once obstacle was removed"),
        }
    }
}
