// Machine side I/O configuration (`SideMode`, `MachineSides`) and 4-slot upgrade cards
// (`EjectorUpgrade`, `OverclockerUpgrade`, `EnergyStorageUpgrade`).

pub mod macerator;

use glam::IVec3;
use serde::{Deserialize, Serialize};

use crate::inventory::{ItemMeta, ItemStack, PORTABLE_BATTERY_CAPACITY_EU};
use crate::voxel::chunk::{
    BlockId, EJECTOR_UPGRADE, ENERGY_STORAGE_UPGRADE, OVERCLOCKER_UPGRADE,
};

pub const UPGRADE_SLOT_COUNT: usize = 4;
pub const ENERGY_UPGRADE_BONUS_EU: u32 = 10_000;
pub const BATTERY_IO_EU_PER_TICK: u32 = 64;

/// Per-face I/O routing mode for industrial machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SideMode {
    Disabled,
    Input,
    Output,
    Both,
}

impl SideMode {
    /// Cycles `Disabled -> Input -> Output -> Disabled` on left-click in the machine UI.
    #[inline]
    pub fn cycle(self) -> Self {
        match self {
            Self::Disabled => Self::Input,
            Self::Input => Self::Output,
            Self::Output | Self::Both => Self::Disabled,
        }
    }

    /// Cycles `Disabled -> Input -> Output -> Both -> Disabled` on right-click.
    #[inline]
    pub fn cycle_with_both(self) -> Self {
        match self {
            Self::Disabled => Self::Input,
            Self::Input => Self::Output,
            Self::Output => Self::Both,
            Self::Both => Self::Disabled,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn allows_input(self) -> bool {
        matches!(self, Self::Input | Self::Both)
    }

    #[inline]
    pub fn allows_output(self) -> bool {
        matches!(self, Self::Output | Self::Both)
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::Input => "Input (Blue)",
            Self::Output => "Output (Orange)",
            Self::Both => "Both (In/Out)",
        }
    }
}

/// World-axis indices inside `MachineSides::modes`:
/// `0 = Down (-Y), 1 = Up (+Y), 2 = North (-Z), 3 = South (+Z), 4 = West (-X), 5 = East (+X)`.
pub const SIDE_DOWN: usize = 0;
pub const SIDE_UP: usize = 1;
pub const SIDE_NORTH: usize = 2;
pub const SIDE_SOUTH: usize = 3;
pub const SIDE_WEST: usize = 4;
pub const SIDE_EAST: usize = 5;

pub const SIDE_OFFSETS: [IVec3; 6] = [
    IVec3::new(0, -1, 0), // 0: Down
    IVec3::new(0, 1, 0),  // 1: Up
    IVec3::new(0, 0, -1), // 2: North
    IVec3::new(0, 0, 1),  // 3: South
    IVec3::new(-1, 0, 0), // 4: West
    IVec3::new(1, 0, 0),  // 5: East
];

/// Relative orientation labels shown on the 6-button cross in the machine UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelativeSide {
    Top,
    Bottom,
    Front,
    Back,
    Left,
    Right,
}

impl RelativeSide {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Top => "T",
            Self::Bottom => "B",
            Self::Front => "F",
            Self::Back => "Bk",
            Self::Left => "L",
            Self::Right => "R",
        }
    }

    pub fn full_name(self) -> &'static str {
        match self {
            Self::Top => "Top (+Y)",
            Self::Bottom => "Bottom (-Y)",
            Self::Front => "Front",
            Self::Back => "Back",
            Self::Left => "Left",
            Self::Right => "Right",
        }
    }

    /// Maps a machine-relative face (`Top, Bottom, Front, Back, Left, Right`) to its
    /// world index (`0..6`: `Down, Up, North, South, West, East`) given `facing`
    /// (`0 = North (-Z), 1 = East (+X), 2 = South (+Z), 3 = West (-X)`).
    pub fn to_world_index(self, facing: u8) -> usize {
        match self {
            Self::Bottom => SIDE_DOWN,
            Self::Top => SIDE_UP,
            Self::Front => match facing & 0x03 {
                0 => SIDE_NORTH,
                1 => SIDE_EAST,
                2 => SIDE_SOUTH,
                _ => SIDE_WEST,
            },
            Self::Back => match facing & 0x03 {
                0 => SIDE_SOUTH,
                1 => SIDE_WEST,
                2 => SIDE_NORTH,
                _ => SIDE_EAST,
            },
            Self::Left => match facing & 0x03 {
                0 => SIDE_WEST,
                1 => SIDE_NORTH,
                2 => SIDE_EAST,
                _ => SIDE_SOUTH,
            },
            Self::Right => match facing & 0x03 {
                0 => SIDE_EAST,
                1 => SIDE_SOUTH,
                2 => SIDE_WEST,
                _ => SIDE_NORTH,
            },
        }
    }
}

/// 6-face I/O mode table stored on every machine (`Down, Up, North, South, West, East`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineSides {
    pub modes: [SideMode; 6], // Down, Up, North, South, West, East
}

impl Default for MachineSides {
    fn default() -> Self {
        Self {
            // Default: Top = Input, Bottom = Output, North/South = Output/Disabled
            modes: [
                SideMode::Output,   // Down (-Y)
                SideMode::Input,    // Up (+Y)
                SideMode::Output,   // North (-Z)
                SideMode::Disabled, // South (+Z)
                SideMode::Disabled, // West (-X)
                SideMode::Disabled, // East (+X)
            ],
        }
    }
}

impl MachineSides {
    pub fn get_relative(&self, rel: RelativeSide, facing: u8) -> SideMode {
        self.modes[rel.to_world_index(facing)]
    }

    pub fn set_relative(&mut self, rel: RelativeSide, facing: u8, mode: SideMode) {
        let idx = rel.to_world_index(facing);
        self.modes[idx] = mode;
    }
}

/// True if `id` is a valid machine upgrade module that can be placed into the 4 upgrade slots.
#[inline]
pub fn is_upgrade_item(id: BlockId) -> bool {
    matches!(
        id,
        EJECTOR_UPGRADE | OVERCLOCKER_UPGRADE | ENERGY_STORAGE_UPGRADE
    )
}

/// Aggregated effect of the 4 upgrade slots on a machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpgradeStats {
    pub has_ejector: bool,
    pub overclocker_count: u32,
    pub energy_storage_count: u32,
}

impl UpgradeStats {
    pub fn from_slots(slots: &[Option<ItemStack>; UPGRADE_SLOT_COUNT]) -> Self {
        let mut has_ejector = false;
        let mut overclocker_count = 0u32;
        let mut energy_storage_count = 0u32;

        for s in slots.iter().flatten() {
            if s.count == 0 {
                continue;
            }
            match s.id {
                EJECTOR_UPGRADE => {
                    has_ejector = true;
                }
                OVERCLOCKER_UPGRADE => {
                    overclocker_count = overclocker_count.saturating_add(s.count as u32);
                }
                ENERGY_STORAGE_UPGRADE => {
                    energy_storage_count = energy_storage_count.saturating_add(s.count as u32);
                }
                _ => {}
            }
        }

        Self {
            has_ejector,
            overclocker_count: overclocker_count.min(12),
            energy_storage_count: energy_storage_count.min(64),
        }
    }

    /// Each Overclocker module multiplies processing duration by `0.8` (clamped to `>= 1` tick).
    #[inline]
    pub fn effective_cook_ticks(&self, base_ticks: u32) -> u32 {
        if self.overclocker_count == 0 {
            return base_ticks.max(1);
        }
        let mult = 0.8_f32.powi(self.overclocker_count as i32);
        ((base_ticks as f32) * mult).round().max(1.0) as u32
    }

    /// Each Overclocker module multiplies energy consumption per tick by `1.3`.
    #[inline]
    pub fn effective_eu_per_tick(&self, base_eu: u32) -> u32 {
        if self.overclocker_count == 0 {
            return base_eu.max(1);
        }
        let mult = 1.3_f32.powi(self.overclocker_count as i32);
        ((base_eu as f32) * mult).round().max(1.0) as u32
    }

    /// Each Energy Storage Upgrade adds `+10,000 EU` to the machine's internal battery capacity.
    #[inline]
    pub fn effective_max_eu(&self, base_max_eu: u32) -> u32 {
        base_max_eu.saturating_add(self.energy_storage_count.saturating_mul(ENERGY_UPGRADE_BONUS_EU))
    }
}

/// Charges any portable battery (`ENERGY_STORAGE_UPGRADE` with `ItemMeta::EnergyStorage`) in `slots`
/// using energy from `source_eu` (up to `max_rate_per_tick` EU per tick).
pub fn charge_batteries_in_slots(
    slots: &mut [Option<ItemStack>],
    source_eu: &mut u32,
    max_rate_per_tick: u32,
) -> u32 {
    if *source_eu == 0 {
        return 0;
    }
    let mut total_transferred = 0u32;
    let mut budget = (*source_eu).min(max_rate_per_tick);

    for slot in slots.iter_mut().flatten() {
        if budget == 0 {
            break;
        }
        if slot.id != ENERGY_STORAGE_UPGRADE && !matches!(slot.metadata, ItemMeta::EnergyStorage { .. }) {
            continue;
        }
        let (mut stored, max_eu) = match slot.metadata {
            ItemMeta::EnergyStorage { stored_eu, max_eu } => (stored_eu, max_eu.max(1)),
            ItemMeta::None => (0, PORTABLE_BATTERY_CAPACITY_EU),
        };
        let room = max_eu.saturating_sub(stored).min(u32::MAX as u64) as u32;
        let add = budget.min(room);
        if add > 0 {
            stored += add as u64;
            *source_eu -= add;
            budget -= add;
            total_transferred += add;
        }
        slot.metadata = ItemMeta::EnergyStorage {
            stored_eu: stored,
            max_eu,
        };
    }

    total_transferred
}

/// Discharges any charged portable battery (`ItemMeta::EnergyStorage { stored_eu > 0, .. }`) in `slots`
/// into a consumer machine's `dest_eu` buffer (up to `dest_max_eu` and `max_rate_per_tick`).
pub fn discharge_batteries_in_slots(
    slots: &mut [Option<ItemStack>],
    dest_eu: &mut u32,
    dest_max_eu: u32,
    max_rate_per_tick: u32,
) -> u32 {
    let room = dest_max_eu.saturating_sub(*dest_eu);
    if room == 0 {
        return 0;
    }
    let mut total_transferred = 0u32;
    let mut needed = room.min(max_rate_per_tick);

    for slot in slots.iter_mut().flatten() {
        if needed == 0 {
            break;
        }
        if let ItemMeta::EnergyStorage { mut stored_eu, max_eu } = slot.metadata {
            if stored_eu > 0 {
                let avail = stored_eu.min(u32::MAX as u64) as u32;
                let take = needed.min(avail);
                stored_eu -= take as u64;
                *dest_eu += take;
                needed -= take;
                total_transferred += take;
                slot.metadata = ItemMeta::EnergyStorage { stored_eu, max_eu };
            }
        }
    }

    total_transferred
}

