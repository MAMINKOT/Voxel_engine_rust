// Declarative 3D Multiblock Pattern Validator (`MultiblockPattern`) and
// the `3x3x4` Hollow-Core Primitive Blast Furnace (`PrimitiveBlastFurnace`).

use std::collections::HashMap;

use glam::IVec3;
use serde::{Deserialize, Serialize};

use crate::crafting::RecipeRegistry;
use crate::inventory::{ItemStack, MAX_STACK};
use crate::sim::machines::{MachineSides, UpgradeStats, UPGRADE_SLOT_COUNT};
use crate::voxel::chunk::{
    base_block_id, BlockId, AIR, BLAST_FURNACE_CONTROLLER, CHARCOAL, COAL_ORE, FIREBRICK,
};

pub const BLAST_FURNACE_COOK_TICKS: u32 = 800;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockRequirement {
    Exact(BlockId),
    Air,
    #[allow(dead_code)]
    Any,
}

impl BlockRequirement {
    #[inline]
    pub fn matches(self, actual: BlockId) -> bool {
        let base = base_block_id(actual);
        match self {
            Self::Exact(expected) => base == expected,
            Self::Air => base == AIR,
            Self::Any => true,
        }
    }
}

/// Declarative 3D symbolic pattern for multiblock validation (`size = [width_x, height_y, depth_z]`).
/// Pattern coordinates are defined in the canonical orientation where the controller's front face
/// points toward `+Z` (`facing = 2`, South), with `controller_offset` marking the `(x, y, z)` cell
/// occupied by the controller inside the pattern.
pub struct MultiblockPattern {
    pub size: IVec3,
    pub controller_offset: IVec3,
    pub layers: Vec<&'static [&'static str]>,
    pub legend: HashMap<char, BlockRequirement>,
}

impl MultiblockPattern {
    /// Rotates a pattern-relative offset `(dx, dy, dz)` (relative to `controller_offset` in
    /// canonical `+Z` front orientation) into world space for a controller with `facing`
    /// (`0 = North (-Z), 1 = East (+X), 2 = South (+Z), 3 = West (-X)`).
    #[inline]
    pub fn rotate_offset(rel: IVec3, facing: u8) -> IVec3 {
        match facing & 0x03 {
            // Canonical front is +Z (facing == 2); rotate around Y for other facings:
            0 => IVec3::new(-rel.x, rel.y, -rel.z), // North (-Z)
            1 => IVec3::new(rel.z, rel.y, -rel.x),  // East (+X)
            2 => rel,                               // South (+Z)
            _ => IVec3::new(-rel.z, rel.y, rel.x),  // West (-X)
        }
    }

    /// Validates whether the 3D world around `controller_pos` (with horizontal `facing`)
    /// satisfies every symbol in `self.layers`.
    pub fn validate<F: Fn(IVec3) -> BlockId>(
        &self,
        controller_pos: IVec3,
        facing: u8,
        get_block: F,
    ) -> bool {
        for (y, layer) in self.layers.iter().enumerate() {
            if y as i32 >= self.size.y {
                break;
            }
            for (z, row) in layer.iter().enumerate() {
                if z as i32 >= self.size.z {
                    break;
                }
                for (x, ch) in row.chars().enumerate() {
                    if x as i32 >= self.size.x {
                        break;
                    }
                    let Some(&req) = self.legend.get(&ch) else {
                        continue;
                    };
                    let rel = IVec3::new(x as i32, y as i32, z as i32) - self.controller_offset;
                    let world_pos = controller_pos + Self::rotate_offset(rel, facing);
                    if !req.matches(get_block(world_pos)) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Returns the `3x3x4` Hollow-Core `PrimitiveBlastFurnace` pattern:
///   • Layer 0 (bottom, `y = 0`): `3x3` solid `Firebrick`
///   • Layer 1 (`y = 1`): `3x3` ring of `Firebrick`, `BlastFurnaceController` (`'C'`) at front-center `(1, 1, 2)`, hollow `Air` (`' '`) at `(1, 1, 1)`
///   • Layer 2 (`y = 2`): `3x3` ring of `Firebrick`, hollow `Air` center
///   • Layer 3 (top, `y = 3`): `3x3` ring of `Firebrick`, open chimney `Air` center
pub fn primitive_blast_furnace_pattern() -> MultiblockPattern {
    let mut legend = HashMap::new();
    legend.insert('F', BlockRequirement::Exact(FIREBRICK));
    legend.insert('C', BlockRequirement::Exact(BLAST_FURNACE_CONTROLLER));
    legend.insert(' ', BlockRequirement::Air);

    const LAYER_0: &[&str] = &["FFF", "FFF", "FFF"];
    const LAYER_1: &[&str] = &["FFF", "F F", "FCF"];
    const LAYER_2: &[&str] = &["FFF", "F F", "FFF"];
    const LAYER_3: &[&str] = &["FFF", "F F", "FFF"];

    MultiblockPattern {
        size: IVec3::new(3, 4, 3),
        controller_offset: IVec3::new(1, 1, 2),
        layers: vec![LAYER_0, LAYER_1, LAYER_2, LAYER_3],
        legend,
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct PrimitiveBlastFurnace {
    pub input: Option<ItemStack>,
    pub fuel: Option<ItemStack>,
    pub output: Option<ItemStack>,
    pub byproduct: Option<ItemStack>,
    pub progress: u32,
    pub total_ticks: u32,
    pub formed: bool,
    pub is_active: bool,
    /// True if a brick was broken mid-smelt, aborting the batch and releasing a burst of smoke.
    pub smoke_burst: bool,
    #[serde(default)]
    pub sides: MachineSides,
    #[serde(default)]
    pub upgrades: [Option<ItemStack>; UPGRADE_SLOT_COUNT],
}

impl Default for PrimitiveBlastFurnace {
    fn default() -> Self {
        Self {
            input: None,
            fuel: None,
            output: None,
            byproduct: None,
            progress: 0,
            total_ticks: BLAST_FURNACE_COOK_TICKS,
            formed: false,
            is_active: false,
            smoke_burst: false,
            sides: MachineSides::default(),
            upgrades: [None; UPGRADE_SLOT_COUNT],
        }
    }
}

impl PrimitiveBlastFurnace {
    pub fn is_valid_fuel(id: BlockId) -> bool {
        matches!(base_block_id(id), COAL_ORE | CHARCOAL)
    }

    /// Checks whether the `3x3x4` Firebrick structure around `controller_pos` is intact.
    /// Automatically checks the controller's stored `facing` first, then falls back to any of the
    /// 4 horizontal orientations so hand-built furnaces form regardless of placement angle.
    pub fn check_structure<F: Fn(IVec3) -> BlockId>(
        &self,
        controller_pos: IVec3,
        facing: u8,
        get_block: F,
    ) -> bool {
        let pattern = primitive_blast_furnace_pattern();
        if pattern.validate(controller_pos, facing, &get_block) {
            return true;
        }
        for alt in 0..4u8 {
            if alt != (facing & 0x03) && pattern.validate(controller_pos, alt, &get_block) {
                return true;
            }
        }
        false
    }

    /// Advances the Primitive Blast Furnace by 1 tick.
    /// If the structure is broken while active, immediately aborts smelting (`progress = 0`),
    /// sets `formed = false`, and triggers `smoke_burst = true`.
    /// Returns `true` when a steel smelting cycle completes.
    pub fn step<F: Fn(IVec3) -> BlockId>(
        &mut self,
        controller_pos: IVec3,
        facing: u8,
        recipes: &RecipeRegistry,
        get_block: F,
    ) -> bool {
        let now_formed = self.check_structure(controller_pos, facing, get_block);
        if !now_formed {
            if self.is_active || self.progress > 0 {
                log::warn!(
                    "[Multiblock] Primitive Blast Furnace at {:?} broken mid-smelt! Releasing smoke & halting.",
                    controller_pos
                );
                self.smoke_burst = true;
            }
            self.formed = false;
            self.is_active = false;
            self.progress = 0;
            return false;
        }
        self.formed = true;

        let (Some(in_stack), Some(fuel_stack)) = (self.input, self.fuel) else {
            self.progress = 0;
            self.is_active = false;
            return false;
        };
        if !Self::is_valid_fuel(fuel_stack.id) {
            self.progress = 0;
            self.is_active = false;
            return false;
        }
        let Some((req_in, req_fuel, out_stack, byp_stack, cook_ticks)) =
            recipes.match_blast_furnace(in_stack.id)
        else {
            self.progress = 0;
            self.is_active = false;
            return false;
        };
        if in_stack.count < req_in || fuel_stack.count < req_fuel {
            self.progress = 0;
            self.is_active = false;
            return false;
        }

        let out_fits = match self.output {
            None => true,
            Some(cur) => cur.id == out_stack.id && cur.count + out_stack.count <= MAX_STACK,
        };
        let byp_fits = match (self.byproduct, byp_stack) {
            (_, None) => true,
            (None, Some(_)) => true,
            (Some(cur), Some(byp)) => cur.id == byp.id && cur.count + byp.count <= MAX_STACK,
        };
        if !out_fits || !byp_fits {
            self.progress = 0;
            self.is_active = false;
            return false;
        }

        let stats = UpgradeStats::from_slots(&self.upgrades);
        self.total_ticks = stats.effective_cook_ticks(cook_ticks as u32);
        self.is_active = true;
        self.smoke_burst = false;
        self.progress += 1;

        if self.progress >= self.total_ticks {
            let mut next_in = in_stack;
            next_in.count = next_in.count.saturating_sub(req_in);
            self.input = (next_in.count > 0).then_some(next_in);

            let mut next_fuel = fuel_stack;
            next_fuel.count = next_fuel.count.saturating_sub(req_fuel);
            self.fuel = (next_fuel.count > 0).then_some(next_fuel);

            match &mut self.output {
                Some(cur) => cur.count += out_stack.count,
                None => self.output = Some(out_stack),
            }
            if let Some(byp) = byp_stack {
                match &mut self.byproduct {
                    Some(cur) => cur.count += byp.count,
                    None => self.byproduct = Some(byp),
                }
            }
            self.progress = 0;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::chunk::{DARK_ASH, IRON_INGOT, STEEL_INGOT};

    fn build_valid_blast_furnace_map(ctrl: IVec3) -> HashMap<IVec3, BlockId> {
        let mut map = HashMap::new();
        // Controller at (0, 1, 2) with facing = 2 (+Z front), structure spans x in -1..=1, y in 0..=3, z in 0..=2
        for y in 0..=3 {
            for z in 0..=2 {
                for x in -1..=1 {
                    let p = IVec3::new(ctrl.x + x, ctrl.y - 1 + y, ctrl.z - 2 + z);
                    if y > 0 && x == 0 && z == 1 {
                        // Hollow core + open chimney
                        map.insert(p, AIR);
                    } else if p == ctrl {
                        map.insert(p, BLAST_FURNACE_CONTROLLER);
                    } else {
                        map.insert(p, FIREBRICK);
                    }
                }
            }
        }
        map
    }

    #[test]
    fn primitive_blast_furnace_forms_smelts_steel_and_aborts_if_brick_broken() {
        let ctrl = IVec3::new(10, 5, 10);
        let mut map = build_valid_blast_furnace_map(ctrl);
        let recipes = RecipeRegistry::new();
        let mut bf = PrimitiveBlastFurnace::default();

        assert!(bf.check_structure(ctrl, 2, |p| *map.get(&p).unwrap_or(&AIR)));

        bf.input = Some(ItemStack { id: IRON_INGOT, count: 2 });
        bf.fuel = Some(ItemStack { id: COAL_ORE, count: 4 });

        for _ in 0..BLAST_FURNACE_COOK_TICKS {
            bf.step(ctrl, 2, &recipes, |p| *map.get(&p).unwrap_or(&AIR));
        }

        assert!(bf.formed);
        assert_eq!(bf.output, Some(ItemStack { id: STEEL_INGOT, count: 1 }));
        assert_eq!(bf.byproduct, Some(ItemStack { id: DARK_ASH, count: 1 }));

        // Start second batch for 100 ticks, then break one Firebrick!
        for _ in 0..100 {
            bf.step(ctrl, 2, &recipes, |p| *map.get(&p).unwrap_or(&AIR));
        }
        assert_eq!(bf.progress, 100);
        map.insert(ctrl + IVec3::new(1, 0, 0), AIR);
        bf.step(ctrl, 2, &recipes, |p| *map.get(&p).unwrap_or(&AIR));
        assert!(!bf.formed);
        assert!(!bf.is_active);
        assert_eq!(bf.progress, 0);
        assert!(bf.smoke_burst);
    }
}
