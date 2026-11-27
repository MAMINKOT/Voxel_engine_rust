// Classical player inventory: 9-slot hotbar + 3x9 (27-slot) main backpack + 2x2 / 3x3 crafting
// buffers + cursor stack + `ItemMeta::EnergyStorage` portable battery state.

use serde::{Deserialize, Serialize};

use crate::voxel::chunk::{
    block_name, BlockId, ALLOY_SMELTER, BATBOX, BLAST_FURNACE_BLUEPRINT, BLAST_FURNACE_CONTROLLER,
    CABLE, CHARCOAL, CHEST, COAL_GENERATOR, COAL_ORE, COPPER_INGOT, COPPER_ORE, EJECTOR_UPGRADE,
    ELECTRIC_FURNACE, ENERGY_STORAGE_UPGRADE, FIREBRICK, IRON_INGOT, IRON_ORE, LAVA, LIGHTER,
    MACERATOR, OIL, OVERCLOCKER_UPGRADE, PURPLE_STAINED_GLASS, SIMPLE_FURNACE, STONE, TIN_INGOT,
    TIN_ORE, TNT, TORCH, WATER, WOOD, WORKBENCH,
};

pub const HOTBAR_SIZE: usize = 9;
pub const MAIN_INV_ROWS: usize = 3;
pub const MAIN_INV_COLS: usize = 9;
pub const MAIN_INV_SIZE: usize = MAIN_INV_ROWS * MAIN_INV_COLS;
pub const MAX_STACK: u16 = 64;
pub const PORTABLE_BATTERY_CAPACITY_EU: u64 = 10_000;

/// Per-item metadata stored inside `ItemStack` (e.g. portable battery charge state).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ItemMeta {
    #[default]
    None,
    EnergyStorage {
        stored_eu: u64,
        max_eu: u64,
    },
}

pub fn default_meta_for_item(id: BlockId) -> ItemMeta {
    if id == ENERGY_STORAGE_UPGRADE {
        ItemMeta::EnergyStorage {
            stored_eu: 0,
            max_eu: PORTABLE_BATTERY_CAPACITY_EU,
        }
    } else {
        ItemMeta::None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemStack {
    pub id: BlockId,
    pub count: u16,
    #[serde(default)]
    pub metadata: ItemMeta,
}

impl ItemStack {
    pub fn new(id: BlockId, count: u16) -> Self {
        Self {
            id,
            count,
            metadata: default_meta_for_item(id),
        }
    }

    #[allow(dead_code)]
    pub const fn with_meta(id: BlockId, count: u16, metadata: ItemMeta) -> Self {
        Self {
            id,
            count,
            metadata,
        }
    }

    /// Ensures portable battery items (`ENERGY_STORAGE_UPGRADE`) always carry valid
    /// `ItemMeta::EnergyStorage { stored_eu, max_eu }` metadata.
    pub fn normalized(mut self) -> Self {
        if self.id == ENERGY_STORAGE_UPGRADE && matches!(self.metadata, ItemMeta::None) {
            self.metadata = ItemMeta::EnergyStorage {
                stored_eu: 0,
                max_eu: PORTABLE_BATTERY_CAPACITY_EU,
            };
        }
        self
    }

    /// Returns `Some((stored_eu, max_eu))` if this item stack is an energy storage battery.
    pub fn battery_charge(&self) -> Option<(u64, u64)> {
        match self.metadata {
            ItemMeta::EnergyStorage { stored_eu, max_eu } => Some((stored_eu, max_eu.max(1))),
            ItemMeta::None if self.id == ENERGY_STORAGE_UPGRADE => {
                Some((0, PORTABLE_BATTERY_CAPACITY_EU))
            }
            ItemMeta::None => None,
        }
    }
}

pub struct PlayerInventory {
    pub hotbar: [Option<ItemStack>; HOTBAR_SIZE],
    pub main: [Option<ItemStack>; MAIN_INV_SIZE],
    /// 2x2 hand-crafting grid inside the player inventory window (`E`).
    pub craft_2x2: [Option<ItemStack>; 4],
    /// 3x3 crafting grid used while a `Workbench` window is open.
    pub craft_3x3: [Option<ItemStack>; 9],
    pub selected_slot: usize,
    /// Item stack currently held on the mouse cursor while the UI is open.
    pub cursor_item: Option<ItemStack>,
}

impl PlayerInventory {
    pub fn new() -> Self {
        let mut hotbar = [None; HOTBAR_SIZE];
        hotbar[0] = Some(ItemStack::new(LIGHTER, 1));
        hotbar[1] = Some(ItemStack::new(BLAST_FURNACE_BLUEPRINT, 4));
        hotbar[2] = Some(ItemStack::new(TORCH, 32));
        hotbar[3] = Some(ItemStack::new(PURPLE_STAINED_GLASS, 32));
        hotbar[4] = Some(ItemStack::new(WATER, 32));
        hotbar[5] = Some(ItemStack::new(LAVA, 32));
        hotbar[6] = Some(ItemStack::new(WORKBENCH, 2));
        hotbar[7] = Some(ItemStack::new(ALLOY_SMELTER, 2));
        hotbar[8] = Some(ItemStack::new(COAL_GENERATOR, 4));

        let mut main = [None; MAIN_INV_SIZE];
        main[0] = Some(ItemStack::new(CABLE, 32));
        main[1] = Some(ItemStack::new(BATBOX, 2));
        main[2] = Some(ItemStack::new(ELECTRIC_FURNACE, 2));
        main[3] = Some(ItemStack::new(SIMPLE_FURNACE, 2));
        main[4] = Some(ItemStack::new(CHEST, 2));
        main[5] = Some(ItemStack::new(OIL, 16));
        main[6] = Some(ItemStack::new(COAL_ORE, 32));
        main[7] = Some(ItemStack::new(COPPER_ORE, 32));
        main[8] = Some(ItemStack::new(TIN_ORE, 32));
        main[9] = Some(ItemStack::new(IRON_ORE, 32));
        main[10] = Some(ItemStack::new(COPPER_INGOT, 24));
        main[11] = Some(ItemStack::new(TIN_INGOT, 16));
        main[12] = Some(ItemStack::new(IRON_INGOT, 16));
        main[13] = Some(ItemStack::new(WOOD, 32));
        main[14] = Some(ItemStack::new(STONE, 32));
        main[15] = Some(ItemStack::new(MACERATOR, 2));
        main[16] = Some(ItemStack::new(FIREBRICK, 64));
        main[17] = Some(ItemStack::new(BLAST_FURNACE_CONTROLLER, 2));
        main[18] = Some(ItemStack::new(CHARCOAL, 32));
        main[19] = Some(ItemStack::new(EJECTOR_UPGRADE, 8));
        main[20] = Some(ItemStack::new(OVERCLOCKER_UPGRADE, 8));
        main[21] = Some(ItemStack::new(ENERGY_STORAGE_UPGRADE, 1));
        main[22] = Some(ItemStack::new(TNT, 32));

        Self {
            hotbar,
            main,
            craft_2x2: [None; 4],
            craft_3x3: [None; 9],
            selected_slot: 0,
            cursor_item: None,
        }
    }

    pub fn select(&mut self, slot: usize) {
        if slot < HOTBAR_SIZE {
            self.selected_slot = slot;
        }
    }

    /// Moves the hotbar selection by `delta` slots, wrapping around.
    pub fn cycle(&mut self, delta: i32) {
        let n = HOTBAR_SIZE as i32;
        self.selected_slot = (self.selected_slot as i32 + delta).rem_euclid(n) as usize;
    }

    pub fn selected_stack(&self) -> Option<ItemStack> {
        self.hotbar[self.selected_slot]
    }

    /// Removes one item from the selected hotbar slot (clearing it when it reaches 0).
    pub fn take_one_selected(&mut self) -> Option<BlockId> {
        let stack = self.hotbar[self.selected_slot].as_mut()?;
        let id = stack.id;
        stack.count -= 1;
        if stack.count == 0 {
            self.hotbar[self.selected_slot] = None;
        }
        Some(id)
    }

    pub fn can_add(&self, id: BlockId) -> bool {
        let default_meta = default_meta_for_item(id);
        self.hotbar.iter().chain(self.main.iter()).any(|s| {
            s.map_or(true, |s| {
                s.id == id && s.metadata == default_meta && s.count < MAX_STACK
            })
        })
    }

    /// Adds items into the hotbar first, then the 3x9 main grid, stacking onto existing
    /// stacks with matching metadata before filling empty slots. Returns how many items did not fit.
    pub fn add(&mut self, id: BlockId, count: u16) -> u16 {
        self.add_with_meta(id, count, default_meta_for_item(id))
    }

    pub fn add_with_meta(&mut self, id: BlockId, mut count: u16, metadata: ItemMeta) -> u16 {
        // Charged batteries do not stack with differently charged batteries; keep batteries at max 1 per slot if charged
        let max_for_item = if matches!(metadata, ItemMeta::EnergyStorage { stored_eu, .. } if stored_eu > 0)
        {
            1
        } else {
            MAX_STACK
        };

        for slot in self.hotbar.iter_mut().chain(self.main.iter_mut()).flatten() {
            if slot.id == id && slot.metadata == metadata && slot.count < max_for_item {
                let moved = count.min(max_for_item - slot.count);
                slot.count += moved;
                count -= moved;
                if count == 0 {
                    return 0;
                }
            }
        }
        for slot in self.hotbar.iter_mut().chain(self.main.iter_mut()) {
            if count == 0 {
                break;
            }
            if slot.is_none() {
                let moved = count.min(max_for_item);
                *slot = Some(ItemStack {
                    id,
                    count: moved,
                    metadata,
                });
                count -= moved;
            }
        }
        count
    }

    /// Returns any item held on the cursor or left inside the 2x2 / 3x3 crafting grids
    /// back into the player's inventory when the UI closes. Returns overflow stacks.
    pub fn return_cursor_and_crafting(&mut self) -> Vec<ItemStack> {
        let mut overflow = Vec::new();
        let mut to_return: Vec<ItemStack> = Vec::new();
        if let Some(held) = self.cursor_item.take() {
            to_return.push(held);
        }
        for slot in self.craft_2x2.iter_mut().chain(self.craft_3x3.iter_mut()) {
            if let Some(s) = slot.take() {
                to_return.push(s);
            }
        }
        for item in to_return {
            let rem = self.add_with_meta(item.id, item.count, item.metadata);
            if rem > 0 {
                overflow.push(ItemStack {
                    id: item.id,
                    count: rem,
                    metadata: item.metadata,
                });
            }
        }
        overflow
    }

    /// e.g. `[Slot 1: Stone x14]`
    pub fn status_line(&self) -> String {
        match self.selected_stack() {
            Some(s) => format!(
                "[Slot {}: {} x{}]",
                self.selected_slot + 1,
                block_name(s.id),
                s.count
            ),
            None => format!("[Slot {}: empty]", self.selected_slot + 1),
        }
    }
}

/// Standard slot interaction (left click = swap/merge all, right click = split/place one).
/// If `filter` is provided, only items accepted by `filter(id)` may be placed into `slot`.
pub fn interact_slot<F: Fn(BlockId) -> bool>(
    slot: &mut Option<ItemStack>,
    cursor: &mut Option<ItemStack>,
    right_click: bool,
    filter: F,
) {
    if !right_click {
        match (*slot, *cursor) {
            (None, None) => {}
            (Some(_), None) => {
                *cursor = slot.take();
            }
            (None, Some(held)) => {
                if filter(held.id) {
                    *slot = cursor.take().map(ItemStack::normalized);
                }
            }
            (Some(mut s), Some(mut held)) => {
                if s.id == held.id && s.metadata == held.metadata && filter(held.id) {
                    let space = MAX_STACK.saturating_sub(s.count);
                    let moved = held.count.min(space);
                    s.count += moved;
                    held.count -= moved;
                    *slot = Some(s);
                    *cursor = if held.count > 0 { Some(held) } else { None };
                } else if filter(held.id) {
                    *slot = Some(held.normalized());
                    *cursor = Some(s);
                }
            }
        }
    } else {
        match (*slot, *cursor) {
            (None, None) => {}
            (Some(mut s), None) => {
                let take = (s.count + 1) / 2;
                s.count -= take;
                *cursor = Some(ItemStack {
                    id: s.id,
                    count: take,
                    metadata: s.metadata,
                });
                *slot = if s.count > 0 { Some(s) } else { None };
            }
            (None, Some(mut held)) => {
                if filter(held.id) {
                    *slot = Some(
                        ItemStack {
                            id: held.id,
                            count: 1,
                            metadata: held.metadata,
                        }
                        .normalized(),
                    );
                    held.count -= 1;
                    *cursor = if held.count > 0 { Some(held) } else { None };
                }
            }
            (Some(mut s), Some(mut held)) => {
                if s.id == held.id
                    && s.metadata == held.metadata
                    && s.count < MAX_STACK
                    && filter(held.id)
                {
                    s.count += 1;
                    held.count -= 1;
                    *slot = Some(s);
                    *cursor = if held.count > 0 { Some(held) } else { None };
                }
            }
        }
    }
}
