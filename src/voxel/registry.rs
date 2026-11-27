// Declarative Block & Item Registry (`src/voxel/registry.rs`).
//
// Provides a single declarative configuration API (`register_block`, `BlockRegistry::register`,
// and the `register_blocks!` macro) so new blocks can be registered in one statement:
//
// ```rust
// register_block(BlockDef {
//     id: 55,
//     name: "Advanced Machine Casing",
//     textures: FaceTextures::all("machine_casing.png"),
//     is_opaque: true,
//     light_emission: 0,
//     hardness: 3.5,
// });
// ```

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use crate::voxel::blocks::BLOCK_DEFS;
use crate::voxel::chunk::{block_name, is_translucent, BlockId, ALL_ITEMS};

/// Per-face texture configuration for a block (`Top, Bottom, North, South, East, West`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceTextures {
    pub top: &'static str,
    pub bottom: &'static str,
    pub north: &'static str,
    pub south: &'static str,
    pub east: &'static str,
    pub west: &'static str,
}

#[allow(dead_code)]
impl FaceTextures {
    /// Applies the same texture PNG to all 6 faces of the cube.
    pub const fn all(tex: &'static str) -> Self {
        Self {
            top: tex,
            bottom: tex,
            north: tex,
            south: tex,
            east: tex,
            west: tex,
        }
    }

    /// Applies distinct top, bottom, and uniform horizontal side textures (e.g. `Grass`, `TNT`, `Sandstone`).
    pub const fn top_bottom_sides(
        top: &'static str,
        bottom: &'static str,
        sides: &'static str,
    ) -> Self {
        Self {
            top,
            bottom,
            north: sides,
            south: sides,
            east: sides,
            west: sides,
        }
    }

    /// Applies one texture to top & bottom caps and another to the 4 vertical faces (e.g. `Wood Log`, `Bookshelf`).
    pub const fn pillar(top_bottom: &'static str, sides: &'static str) -> Self {
        Self::top_bottom_sides(top_bottom, top_bottom, sides)
    }

    /// Applies top, bottom, front (`south`), and casing side textures for directional machines.
    pub const fn machine(
        top: &'static str,
        bottom: &'static str,
        front: &'static str,
        sides: &'static str,
    ) -> Self {
        Self {
            top,
            bottom,
            north: sides,
            south: front,
            east: sides,
            west: sides,
        }
    }
}

/// Complete declarative definition of a voxel block in `BlockRegistry`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockDef {
    pub id: BlockId,
    pub name: &'static str,
    pub textures: FaceTextures,
    pub is_opaque: bool,
    pub light_emission: u8,
    pub hardness: f32,
}

/// Central runtime & compile-time registry of all voxel block definitions.
#[allow(dead_code)]
pub struct BlockRegistry {
    entries: HashMap<BlockId, BlockDef>,
}

static GLOBAL_BLOCK_REGISTRY: OnceLock<RwLock<BlockRegistry>> = OnceLock::new();

#[allow(dead_code)]
impl BlockRegistry {
    /// Creates a registry pre-populated with all built-in engine blocks from `BLOCK_DEFS` and `ALL_ITEMS`.
    pub fn with_defaults() -> Self {
        let mut entries = HashMap::with_capacity(ALL_ITEMS.len() + 16);
        for &id in &ALL_ITEMS {
            entries.insert(
                id,
                BlockDef {
                    id,
                    name: block_name(id),
                    textures: FaceTextures::all("stone.png"),
                    is_opaque: !is_translucent(id),
                    light_emission: 0,
                    hardness: 1.5,
                },
            );
        }
        for b in BLOCK_DEFS {
            let light_emission = (b.emission * 6.0).round().clamp(0.0, 15.0) as u8;
            entries.insert(
                b.id,
                BlockDef {
                    id: b.id,
                    name: b.name,
                    textures: FaceTextures {
                        top: b.top_tex,
                        bottom: b.bottom_tex,
                        north: b.north_tex,
                        south: b.south_tex,
                        east: b.east_tex,
                        west: b.west_tex,
                    },
                    is_opaque: b.is_opaque,
                    light_emission,
                    hardness: 1.5,
                },
            );
        }
        Self { entries }
    }

    pub fn global() -> &'static RwLock<BlockRegistry> {
        GLOBAL_BLOCK_REGISTRY.get_or_init(|| RwLock::new(Self::with_defaults()))
    }

    /// Registers or overrides a block definition in the global `BlockRegistry`.
    pub fn register(def: BlockDef) {
        if let Ok(mut reg) = Self::global().write() {
            reg.entries.insert(def.id, def);
        }
    }

    /// Looks up a registered `BlockDef` by its numeric `BlockId`.
    pub fn get(id: BlockId) -> Option<BlockDef> {
        Self::global()
            .read()
            .ok()
            .and_then(|reg| reg.entries.get(&id).copied())
    }

    /// Returns the total number of registered blocks.
    pub fn len() -> usize {
        Self::global()
            .read()
            .map(|reg| reg.entries.len())
            .unwrap_or(0)
    }
}

/// Top-level declarative helper for registering a new block in one call:
/// ```ignore
/// register_block(BlockDef {
///     id: 55,
///     name: "Advanced Machine Casing",
///     textures: FaceTextures::all("machine_casing.png"),
///     is_opaque: true,
///     light_emission: 0,
///     hardness: 3.5,
/// });
/// ```
#[allow(dead_code)]
pub fn register_block(def: BlockDef) {
    BlockRegistry::register(def);
}

/// Declarative macro to register multiple blocks in a single block table.
#[macro_export]
macro_rules! register_blocks {
    ( $( $def:expr ),* $(,)? ) => {
        $(
            $crate::voxel::registry::register_block($def);
        )*
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarative_register_block_stores_and_retrieves_definition() {
        register_block(BlockDef {
            id: 250,
            name: "Advanced Machine Casing",
            textures: FaceTextures::all("machine_casing.png"),
            is_opaque: true,
            light_emission: 0,
            hardness: 3.5,
        });

        let fetched = BlockRegistry::get(250).expect("registered block must be found");
        assert_eq!(fetched.name, "Advanced Machine Casing");
        assert_eq!(fetched.textures, FaceTextures::all("machine_casing.png"));
        assert!(fetched.is_opaque);
        assert_eq!(fetched.light_emission, 0);
        assert!((fetched.hardness - 3.5).abs() < 1e-6);
        assert!(BlockRegistry::len() >= 40);
    }
}
