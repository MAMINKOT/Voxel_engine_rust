// LV Macerator (Ore Crusher / Doubler: 1x Ore -> 2x Crushed Ore, 300 ticks @ 2 EU/t = 600 EU)
// and machine side routing configuration (Top = Input, Sides = Reagent/Fuel, Bottom/Back = Auto-Output).

use glam::IVec3;
use serde::{Deserialize, Serialize};

use crate::crafting::RecipeRegistry;
use crate::inventory::{ItemStack, MAIN_INV_SIZE, MAX_STACK};
use crate::sim::machines::{
    discharge_batteries_in_slots, MachineSides, UpgradeStats, BATTERY_IO_EU_PER_TICK,
    UPGRADE_SLOT_COUNT,
};
use crate::voxel::blocks::BlockFace;

pub const MACERATOR_MAX_EU: u32 = 1200;
pub const MACERATOR_MAX_IN_EU_PER_TICK: u32 = 32;
pub const MACERATOR_RECIPE_EU_PER_TICK: u32 = 2;
pub const MACERATOR_DEFAULT_TICKS: u32 = 300;

/// Directional slot routing role for machine faces.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideRole {
    /// Top face (`+Y`): raw ore / primary input slot.
    TopInput,
    /// Horizontal side faces: secondary reagent or fuel slot.
    SideReagentOrFuel,
    /// Bottom (`-Y`) or Back face (opposite to `facing`): finished product auto-output.
    BottomOrBackOutput,
}

/// Returns the unit vector pointing out of the back face of a block with `facing`
/// (`0 = North (-Z), 1 = East (+X), 2 = South (+Z), 3 = West (-X)`).
#[allow(dead_code)]
#[inline]
pub fn back_offset_for_facing(facing: u8) -> IVec3 {
    match facing & 0x03 {
        0 => IVec3::new(0, 0, 1),  // front is -Z -> back is +Z
        1 => IVec3::new(-1, 0, 0), // front is +X -> back is -X
        2 => IVec3::new(0, 0, -1), // front is +Z -> back is -Z
        _ => IVec3::new(1, 0, 0),  // front is -X -> back is +X
    }
}

#[allow(dead_code)]
#[inline]
pub fn side_role_for(face: BlockFace, facing: u8) -> SideRole {
    if face == BlockFace::PosY {
        return SideRole::TopInput;
    }
    if face == BlockFace::NegY {
        return SideRole::BottomOrBackOutput;
    }
    let back_face = match facing & 0x03 {
        0 => BlockFace::PosZ,
        1 => BlockFace::NegX,
        2 => BlockFace::NegZ,
        _ => BlockFace::PosX,
    };
    if face == back_face {
        SideRole::BottomOrBackOutput
    } else {
        SideRole::SideReagentOrFuel
    }
}

/// Tries to move as many items as possible from `output_slot` into `chest_slots` (first matching
/// non-full stack, then first empty slot). Returns `true` if any items were transferred.
pub fn try_eject_into_chest_slots(
    output_slot: &mut Option<ItemStack>,
    chest_slots: &mut [Option<ItemStack>; MAIN_INV_SIZE],
) -> bool {
    let Some(mut stack) = *output_slot else {
        return false;
    };
    if stack.count == 0 {
        *output_slot = None;
        return false;
    }
    let initial = stack.count;

    // 1. Merge into existing partial stacks of the same item ID
    for slot in chest_slots.iter_mut() {
        if let Some(existing) = slot {
            if existing.id == stack.id && existing.count < MAX_STACK {
                let space = MAX_STACK - existing.count;
                let moved = stack.count.min(space);
                existing.count += moved;
                stack.count -= moved;
                if stack.count == 0 {
                    *output_slot = None;
                    return true;
                }
            }
        }
    }

    // 2. Place remaining items into the first empty slot
    for slot in chest_slots.iter_mut() {
        if slot.is_none() {
            *slot = Some(stack);
            *output_slot = None;
            return true;
        }
    }

    let changed = stack.count != initial;
    *output_slot = (stack.count > 0).then_some(stack);
    changed
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Macerator {
    pub input: Option<ItemStack>,
    pub output: Option<ItemStack>,
    pub cook_progress: u32,
    pub cook_total: u32,
    pub stored_eu: u32,
    pub max_eu: u32,
    pub is_active: bool,
    #[serde(default)]
    pub sides: MachineSides,
    #[serde(default)]
    pub upgrades: [Option<ItemStack>; UPGRADE_SLOT_COUNT],
}

impl Default for Macerator {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            cook_progress: 0,
            cook_total: MACERATOR_DEFAULT_TICKS,
            stored_eu: 0,
            max_eu: MACERATOR_MAX_EU,
            is_active: false,
            sides: MachineSides::default(),
            upgrades: [None; UPGRADE_SLOT_COUNT],
        }
    }
}

impl Macerator {
    pub fn refresh_capacity(&mut self) {
        let stats = UpgradeStats::from_slots(&self.upgrades);
        self.max_eu = stats.effective_max_eu(MACERATOR_MAX_EU);
        self.stored_eu = self.stored_eu.min(self.max_eu);
        discharge_batteries_in_slots(
            &mut self.upgrades,
            &mut self.stored_eu,
            self.max_eu,
            BATTERY_IO_EU_PER_TICK,
        );
    }

    /// Advances ore crushing by 1 tick (base: `2 EU/t` for `300` ticks = `600 EU`,
    /// scaled by `OverclockerUpgrade` and `EnergyStorageUpgrade`).
    /// Returns `true` when an operation completes and new output is produced.
    pub fn step_macerate(&mut self, recipes: &RecipeRegistry) -> bool {
        let stats = UpgradeStats::from_slots(&self.upgrades);
        self.max_eu = stats.effective_max_eu(MACERATOR_MAX_EU);
        self.stored_eu = self.stored_eu.min(self.max_eu);
        discharge_batteries_in_slots(
            &mut self.upgrades,
            &mut self.stored_eu,
            self.max_eu,
            BATTERY_IO_EU_PER_TICK,
        );

        let Some(in_stack) = self.input else {
            self.cook_progress = 0;
            self.is_active = false;
            return false;
        };
        let Some((recipe_out, cook_ticks)) = recipes.match_macerating(in_stack.id) else {
            self.cook_progress = 0;
            self.is_active = false;
            return false;
        };
        let can_fit = match self.output {
            None => true,
            Some(out) => out.id == recipe_out.id && out.count + recipe_out.count <= MAX_STACK,
        };
        if !can_fit {
            self.cook_progress = 0;
            self.is_active = false;
            return false;
        }
        self.cook_total = stats.effective_cook_ticks(cook_ticks as u32);
        let eu_cost = stats.effective_eu_per_tick(MACERATOR_RECIPE_EU_PER_TICK);

        if self.stored_eu >= eu_cost {
            self.stored_eu -= eu_cost;
            self.cook_progress += 1;
            self.is_active = true;
            if self.cook_progress >= self.cook_total {
                let mut inp = in_stack;
                inp.count -= 1;
                self.input = (inp.count > 0).then_some(inp);
                match &mut self.output {
                    Some(out) => out.count += recipe_out.count,
                    None => self.output = Some(recipe_out),
                }
                self.cook_progress = 0;
                return true;
            }
        } else {
            self.is_active = false;
        }
        false
    }
}
