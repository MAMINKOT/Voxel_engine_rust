// Procedural world: a 16x16 grid of 32³ chunks (256 chunks total, -8..=7 on X and Z)
// generated and greedy-meshed in parallel with `rayon`.
//
// Owns:
//   • Chunk voxel data (`HashMap<IVec3, Chunk>`)
//   • Separate GPU buffers for `opaque_meshes` and `translucent_meshes` (`Water`, `Fire`)
//   • 3D item drops & PrimedTNT dynamic mesh
//   • 20 TPS industrial energy network (`EnergyNetwork`)
//   • Cellular automaton fluid simulator (`FluidSimulator`: Water, Lava, Oil)
//   • Explosions & fire system (`ExplosionSystem`: PrimedTNT, Fire, craters, shockwaves)

use std::collections::{HashMap, HashSet};

use glam::{IVec3, Vec3};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::sim::energy_net::EnergyNetwork;
use crate::sim::explosions::{ExplosionSystem, TNT_FUSE_TICKS};
use crate::voxel::chunk::{
    is_fluid, is_solid_block, with_facing, with_fluid_level, BlockId, Chunk, ACTIVE_MACHINE_FLAG,
    AIR, ANDESITE, BEDROCK, CHUNK_SIZE, COAL_ORE, COPPER_ORE, DANDELION, DEAD_BUSH, DIORITE,
    DIRT, GRANITE, GRASS, IRON_ORE, OAK_LEAVES, ROSE, STONE, TALL_GRASS, TIN_ORE, TNT, WOOD,
};
use crate::voxel::drops::{block_center, build_drops_mesh, Drops};
use crate::voxel::fluid::FluidSimulator;
use crate::voxel::light::compute_padded_light_rect;
use crate::voxel::mesher::{mesh_chunk, ChunkMeshData, MeshData};

/// Chunks span coordinates `CHUNK_MIN..=CHUNK_MAX` on X and Z (`-8..=7` -> 16×16 = 256 chunks).
pub const CHUNK_MIN: i32 = -8;
pub const CHUNK_MAX: i32 = 7;

struct GpuChunkMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    has_water: bool,
}

pub struct World {
    chunks: HashMap<IVec3, Chunk>,
    opaque_meshes: HashMap<IVec3, GpuChunkMesh>,
    translucent_meshes: HashMap<IVec3, GpuChunkMesh>,
    drops_mesh: Option<GpuChunkMesh>,
    pub drops: Drops,
    pub energy: EnergyNetwork,
    pub fluids: FluidSimulator,
    pub explosions: ExplosionSystem,
}

// ─── Procedural generation ───────────────────────────────────────────────────

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 16;
    h
}

fn terrain_height(wx: i32, wz: i32, seed: u64) -> i32 {
    let s_off_x = ((seed & 0xFFFF) as f32) * 0.13;
    let s_off_z = (((seed >> 16) & 0xFFFF) as f32) * 0.17;
    let (x, z) = (wx as f32 + s_off_x, wz as f32 + s_off_z);
    let h = 16.0
        + 5.0 * (x * 0.06).sin()
        + 4.0 * (z * 0.08).cos()
        + 2.5 * ((x + z) * 0.17).sin()
        + 1.5 * ((x - z) * 0.31).cos();
    (h as i32).clamp(3, CHUNK_SIZE as i32 - 8)
}

fn block_for(wx: i32, wy: i32, wz: i32, height: i32, seed: u64) -> BlockId {
    let s32 = (seed ^ (seed >> 32)) as u32;
    if wy == 0 {
        BEDROCK
    } else if wy > height {
        AIR
    } else if wy == height {
        GRASS
    } else if wy >= height - 3 {
        DIRT
    } else {
        // Underground: stone with clustered ore veins (Coal, Copper, Tin, Iron)
        // and geological stone pockets (Granite, Diorite, Andesite).
        let cell = hash3(wx.div_euclid(3), wy.div_euclid(3), wz.div_euclid(3), 1 ^ s32) % 1000;
        let filled = hash3(wx, wy, wz, 2 ^ s32) % 4 != 0;
        if filled && cell < 40 {
            COAL_ORE
        } else if filled && cell < 65 && wy < height - 5 {
            COPPER_ORE
        } else if filled && cell < 88 && wy < height - 5 {
            TIN_ORE
        } else if filled && cell < 112 && wy < height - 7 {
            IRON_ORE
        } else {
            let pocket = hash3(wx.div_euclid(4), wy.div_euclid(4), wz.div_euclid(4), 19 ^ s32) % 100;
            if pocket < 10 {
                GRANITE
            } else if pocket < 19 {
                DIORITE
            } else if pocket < 28 {
                ANDESITE
            } else {
                STONE
            }
        }
    }
}

fn generate_chunk(coord: IVec3, seed: u64) -> Chunk {
    let mut chunk = Chunk::new();
    let n = CHUNK_SIZE as i32;
    let s32 = (seed ^ (seed >> 32)) as u32;

    // 1. Base terrain, stone pockets & ore veins
    for lz in 0..n {
        for lx in 0..n {
            let wx = coord.x * n + lx;
            let wz = coord.z * n + lz;
            let height = terrain_height(wx, wz, seed);
            for y in 0..=height {
                chunk.set_block(lx, y, lz, block_for(wx, y, wz, height, seed));
            }
            // Surface cross-mesh foliage (`TallGrass`, `Rose`, `Dandelion`, `DeadBush`)
            if height + 1 < n {
                let fh = hash3(wx, height + 1, wz, 313 ^ s32) % 1000;
                if fh < 65 {
                    chunk.set_block(lx, height + 1, lz, TALL_GRASS);
                } else if fh < 74 {
                    chunk.set_block(lx, height + 1, lz, DANDELION);
                } else if fh < 81 {
                    chunk.set_block(lx, height + 1, lz, ROSE);
                } else if fh == 999 {
                    chunk.set_block(lx, height + 1, lz, DEAD_BUSH);
                }
            }
        }
    }

    // 2. Dome-shaped Oak Trees (4-5 block WoodLog trunk + 5x5 / 3x3 / cross OakLeaves crown)
    for lz in 2..(n - 2) {
        for lx in 2..(n - 2) {
            let wx = coord.x * n + lx;
            let wz = coord.z * n + lz;
            if wx.abs() <= 5 && wz.abs() <= 5 {
                continue; // keep spawn area clear
            }
            if hash3(wx, 0, wz, 77 ^ s32) % 175 != 0 {
                continue;
            }
            let base_y = terrain_height(wx, wz, seed);
            let trunk_h = 4 + (hash3(wx, 1, wz, 99) % 2) as i32; // 4 or 5 blocks tall
            if base_y + trunk_h + 2 >= n {
                continue;
            }

            // Lower 2 canopy layers: 5x5 around trunk with rounded corners
            for ly in (base_y + trunk_h - 2)..=(base_y + trunk_h - 1) {
                for dz in -2i32..=2 {
                    for dx in -2i32..=2 {
                        if dx.abs() == 2 && dz.abs() == 2 {
                            continue; // cut extreme corners for a dome silhouette
                        }
                        if chunk.get_block(lx + dx, ly, lz + dz) == AIR {
                            chunk.set_block(lx + dx, ly, lz + dz, OAK_LEAVES);
                        }
                    }
                }
            }

            // Top trunk level: 3x3 around trunk (with corners cut on upper crown)
            let top_y = base_y + trunk_h;
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    if chunk.get_block(lx + dx, top_y, lz + dz) == AIR {
                        chunk.set_block(lx + dx, top_y, lz + dz, OAK_LEAVES);
                    }
                }
            }

            // Crown cap (above trunk): cross shape (`|dx| + |dz| <= 1`)
            let cap_y = top_y + 1;
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx.abs() + dz.abs() <= 1 && chunk.get_block(lx + dx, cap_y, lz + dz) == AIR
                    {
                        chunk.set_block(lx + dx, cap_y, lz + dz, OAK_LEAVES);
                    }
                }
            }

            // Place the WoodLog trunk last so it runs cleanly up the center
            for ty in 1..=trunk_h {
                chunk.set_block(lx, base_y + ty, lz, WOOD);
            }
        }
    }

    chunk
}

// ─── World ───────────────────────────────────────────────────────────────────

fn block_opt_in_chunks(chunks: &HashMap<IVec3, Chunk>, p: IVec3) -> Option<BlockId> {
    let n = CHUNK_SIZE as i32;
    let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
    if coord.y < 0 {
        return Some(BEDROCK);
    }
    if coord.y > 0 {
        // Above the 32-high chunk column: return Air only if the ground chunk column is loaded.
        return if chunks.contains_key(&IVec3::new(coord.x, 0, coord.z)) {
            Some(AIR)
        } else {
            None
        };
    }
    chunks.get(&coord).map(|c| {
        c.get_block(
            p.x.rem_euclid(n),
            p.y.rem_euclid(n),
            p.z.rem_euclid(n),
        )
    })
}

fn block_in_chunks(chunks: &HashMap<IVec3, Chunk>, p: IVec3) -> BlockId {
    block_opt_in_chunks(chunks, p).unwrap_or(AIR)
}

impl World {
    pub fn generate(device: &wgpu::Device) -> Self {
        Self::generate_with_seed(device, 0)
    }

    pub fn generate_with_seed(device: &wgpu::Device, seed: u64) -> Self {
        let mut coords = Vec::with_capacity(256);
        for cz in CHUNK_MIN..=CHUNK_MAX {
            for cx in CHUNK_MIN..=CHUNK_MAX {
                coords.push(IVec3::new(cx, 0, cz));
            }
        }

        // Parallel terrain generation across all 256 chunks via Rayon.
        let generated: Vec<(IVec3, Chunk)> = coords
            .par_iter()
            .map(|&coord| (coord, generate_chunk(coord, seed)))
            .collect();

        let chunks: HashMap<IVec3, Chunk> = generated.into_iter().collect();

        let mut world = Self {
            chunks,
            opaque_meshes: HashMap::new(),
            translucent_meshes: HashMap::new(),
            drops_mesh: None,
            drops: Drops::new(),
            energy: EnergyNetwork::new(),
            fluids: FluidSimulator::new(),
            explosions: ExplosionSystem::new(),
        };

        world.remesh_all(device);
        world
    }

    pub fn remesh_all(&mut self, device: &wgpu::Device) {
        let coords: Vec<IVec3> = self.chunks.keys().copied().collect();
        let built_meshes: Vec<(IVec3, ChunkMeshData)> = coords
            .par_iter()
            .map(|&coord| (coord, self.build_mesh(coord)))
            .collect();

        for (coord, data) in built_meshes {
            self.upload(device, coord, data);
        }
    }

    pub fn surface_height_at(&self, wx: i32, wz: i32) -> i32 {
        for y in (0..(CHUNK_SIZE as i32)).rev() {
            if is_solid_block(self.block(IVec3::new(wx, y, wz))) {
                return y + 1;
            }
        }
        20
    }

    pub fn chunks(&self) -> &HashMap<IVec3, Chunk> {
        &self.chunks
    }

    pub fn insert_loaded_chunk(&mut self, coord: IVec3, chunk: Chunk) {
        self.chunks.insert(coord, chunk);
    }

    pub fn active_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Fixed 20 TPS logic tick:
    ///   1. Industrial Energy Network + furnaces/smelters
    ///   2. Cellular Automaton Fluids (Water, Lava, Oil + Obsidian/Cobblestone crystallization)
    ///   3. Fire & PrimedTNT explosions (crater destruction, 40% item drops, shockwave knockback)
    /// Returns any net shockwave velocity impulse to apply to the player.
    pub fn tick(&mut self, device: &wgpu::Device, player_center: Vec3) -> Vec3 {
        let chunks_ref = &self.chunks;
        let mut dirty_positions: Vec<IVec3> = self
            .energy
            .tick_with_world(|p| block_in_chunks(chunks_ref, p));
        let mut total_player_impulse = Vec3::ZERO;

        // Step cellular fluid simulation (rate-limited inside FluidSimulator)
        let chunks_ref = &self.chunks;
        let fluid_edits = self
            .fluids
            .tick(|p| block_opt_in_chunks(chunks_ref, p));
        for (pos, new_id) in fluid_edits {
            let _ = self.set_block_raw(pos, new_id);
            // Always mark dirty because even if `new_id == WATER` was already there, its fluid
            // level (`1..=8`) may have changed, changing its sloped vertex height!
            dirty_positions.push(pos);

            // If Lava flowed next to a TNT block, auto-ignite it!
            if new_id == crate::voxel::chunk::LAVA {
                for d in [
                    IVec3::X,
                    -IVec3::X,
                    IVec3::Y,
                    -IVec3::Y,
                    IVec3::Z,
                    -IVec3::Z,
                ] {
                    let np = pos + d;
                    if self.block(np) == TNT {
                        self.set_block_raw(np, AIR);
                        self.explosions.ignite_tnt(np, TNT_FUSE_TICKS);
                        dirty_positions.push(np);
                    }
                }
            }
        }

        // Step Fire & PrimedTNT explosions
        let chunks_ref = &self.chunks;
        let (fire_changes, detonations) = self
            .explosions
            .tick(player_center, |p| block_in_chunks(chunks_ref, p));
        for (pos, new_id) in fire_changes {
            if self.set_block_raw(pos, new_id) {
                dirty_positions.push(pos);
            }
        }

        let had_detonation = !detonations.is_empty();
        for det in detonations {
            log::info!(
                "[Explosion] TNT detonated at ({:.1}, {:.1}, {:.1}) — {} blocks destroyed",
                det.center.x,
                det.center.y,
                det.center.z,
                det.destroyed_blocks.len()
            );
            total_player_impulse += det.player_impulse;
            for (bp, old_id) in det.destroyed_blocks {
                if self.set_block_raw(bp, AIR) {
                    dirty_positions.push(bp);
                    // Drop any items stored inside destroyed machines/chests
                    let center = block_center(bp);
                    for (stored_id, count) in self.energy.contents(bp) {
                        self.drops.spawn(center, stored_id, count);
                    }
                    self.energy.on_block_changed(bp, old_id, AIR);
                    self.fluids.on_block_changed(bp, AIR);
                }
            }
            for (drop_pos, item_id) in det.spawned_drops {
                self.drops.spawn(drop_pos, item_id, 1);
            }
        }
        if had_detonation {
            // Immediately coalesce nearby explosion drops so they form tidy stacks
            self.drops.merge_nearby_stacks();
            let chunks_ref = &self.chunks;
            self.energy
                .refresh_multiblocks(|p| block_in_chunks(chunks_ref, p));
        }

        if !dirty_positions.is_empty() {
            let radius = if had_detonation { 14 } else { 1 };
            self.remesh_positions_with_radius(device, &dirty_positions, radius);
        }

        total_player_impulse
    }

    /// Safe chunk-boundary block lookup returning `None` if the target chunk is not loaded.
    pub fn get_block_opt(&self, p: IVec3) -> Option<BlockId> {
        block_opt_in_chunks(&self.chunks, p)
    }

    fn get_meta_in_chunks(&self, p: IVec3) -> u8 {
        let n = CHUNK_SIZE as i32;
        if p.y < 0 || p.y >= n {
            return 0;
        }
        let coord = IVec3::new(p.x.div_euclid(n), 0, p.z.div_euclid(n));
        self.chunks
            .get(&coord)
            .map(|c| c.get_meta(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n)))
            .unwrap_or(0)
    }

    /// Safe global fluid level lookup (`0.0..=8.0`) across chunk borders.
    /// Returns `0.0` if the target chunk is unloaded, out of world bounds, or not a fluid.
    pub fn get_fluid_level_clamped(&self, global_x: i32, global_y: i32, global_z: i32) -> f32 {
        let p = IVec3::new(global_x, global_y, global_z);
        let Some(b) = self.get_block_opt(p) else {
            return 0.0;
        };
        if is_fluid(b) {
            self.fluids.level_at(p).unwrap_or(8).clamp(1, 8) as f32
        } else {
            0.0
        }
    }

    /// World-space block lookup across chunk borders. Below the world is bedrock,
    /// above/outside the loaded area is air.
    pub fn block(&self, p: IVec3) -> BlockId {
        block_in_chunks(&self.chunks, p)
    }

    /// True if `p` contains a solid block that stops player/drop AABB movement.
    pub fn is_solid(&self, p: IVec3) -> bool {
        is_solid_block(self.block(p))
    }

    /// True if `p` contains a liquid (`Water`, `Lava`, or `Oil`).
    pub fn is_fluid_at(&self, p: IVec3) -> bool {
        is_fluid(self.block(p))
    }

    /// Returns the normalized fluid flow vector at `p` (`Vec3::ZERO` if stagnant or not a fluid).
    pub fn fluid_flow_at(&self, p: IVec3) -> Vec3 {
        self.fluids.flow_vector_at(p)
    }

    /// Ignites a `TNT` block at `p` into a 60-tick `PrimedTnt` entity.
    pub fn ignite_tnt_at(&mut self, device: &wgpu::Device, p: IVec3) -> bool {
        if self.block(p) != TNT {
            return false;
        }
        if self.set_block_raw(p, AIR) {
            self.explosions.ignite_tnt(p, TNT_FUSE_TICKS);
            self.remesh_positions(device, &[p]);
            return true;
        }
        false
    }

    /// Mutates a single voxel inside `self.chunks` without triggering drops or immediate remesh.
    fn set_block_raw(&mut self, p: IVec3, id: BlockId) -> bool {
        let n = CHUNK_SIZE as i32;
        let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
        let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));
        let Some(chunk) = self.chunks.get_mut(&coord) else {
            return false;
        };
        let old = chunk.get_block(local.x, local.y, local.z);
        if old == id {
            return false;
        }
        chunk.set_block(local.x, local.y, local.z, id);
        chunk.is_dirty = true;
        true
    }

    /// Rebuilds meshes for all chunks touched by `positions` (including neighbor chunks within `border_radius`).
    fn remesh_positions(&mut self, device: &wgpu::Device, positions: &[IVec3]) {
        self.remesh_positions_with_radius(device, positions, 14);
    }

    fn remesh_positions_with_radius(
        &mut self,
        device: &wgpu::Device,
        positions: &[IVec3],
        border_radius: i32,
    ) {
        let n = CHUNK_SIZE as i32;
        let mut dirty_set: HashSet<IVec3> = HashSet::new();
        for &p in positions {
            let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
            let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));
            if self.chunks.contains_key(&coord) {
                dirty_set.insert(coord);
            }
            let min_cx = (p.x - border_radius).div_euclid(n);
            let max_cx = (p.x + border_radius).div_euclid(n);
            let min_cz = (p.z - border_radius).div_euclid(n);
            let max_cz = (p.z + border_radius).div_euclid(n);
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    let c = IVec3::new(cx, coord.y, cz);
                    if self.chunks.contains_key(&c) {
                        dirty_set.insert(c);
                    }
                }
            }
            for axis in 0..3 {
                if local[axis] == 0 {
                    let mut c = coord;
                    c[axis] -= 1;
                    if self.chunks.contains_key(&c) {
                        dirty_set.insert(c);
                    }
                }
                if local[axis] == n - 1 {
                    let mut c = coord;
                    c[axis] += 1;
                    if self.chunks.contains_key(&c) {
                        dirty_set.insert(c);
                    }
                }
            }
        }

        let dirty: Vec<IVec3> = dirty_set.into_iter().collect();
        if dirty.len() > 2 {
            let built: Vec<(IVec3, ChunkMeshData)> = dirty
                .par_iter()
                .map(|&c| (c, self.build_mesh(c)))
                .collect();
            for (c, data) in built {
                self.upload(device, c, data);
            }
        } else {
            for c in dirty {
                let data = self.build_mesh(c);
                self.upload(device, c, data);
            }
        }
    }

    /// Places or replaces a block with explicit horizontal facing (`0=N, 1=E, 2=S, 3=W`).
    pub fn set_block_with_facing(
        &mut self,
        device: &wgpu::Device,
        p: IVec3,
        id: BlockId,
        facing: u8,
    ) -> bool {
        let n = CHUNK_SIZE as i32;
        let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
        let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.set_meta(local.x, local.y, local.z, facing & 0x03);
            chunk.is_dirty = true;
        }
        self.energy.set_machine_facing(p, facing & 0x03);
        self.set_block(device, p, id)
    }

    /// Validates and deploys a `3x3x4` Hollow-Core Primitive Blast Furnace rooted at `place_pos`
    /// with horizontal `facing` (`0..=3`).
    /// If any non-Air/non-foliage block obstructs the `3x3x4` area, returns `Err(chat_message)`
    /// without placing any blocks.
    pub fn deploy_blast_furnace_blueprint(
        &mut self,
        device: &wgpu::Device,
        place_pos: IVec3,
        facing: u8,
    ) -> Result<IVec3, String> {
        use crate::sim::multiblock::deployer::{plan_blast_furnace_deployment, DeployResult};

        let chunks_ref = &self.chunks;
        let plan = plan_blast_furnace_deployment(place_pos, facing, |p| {
            block_in_chunks(chunks_ref, p)
        });
        match plan {
            DeployResult::Blocked { chat_message, .. } => Err(chat_message),
            DeployResult::Ready {
                controller_pos,
                placements,
            } => {
                let n = CHUNK_SIZE as i32;
                let mut touched = Vec::with_capacity(placements.len());
                for (p, target_id, block_facing) in placements {
                    let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
                    let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));
                    let Some(old) = self
                        .chunks
                        .get(&coord)
                        .map(|c| c.get_block(local.x, local.y, local.z))
                    else {
                        continue;
                    };
                    if let Some(chunk) = self.chunks.get_mut(&coord) {
                        chunk.set_meta(local.x, local.y, local.z, block_facing & 0x03);
                        chunk.set_block(local.x, local.y, local.z, target_id);
                        chunk.is_dirty = true;
                    }
                    self.energy.set_machine_facing(p, block_facing & 0x03);
                    self.energy.on_block_changed(p, old, target_id);
                    self.fluids.on_block_changed(p, target_id);
                    self.explosions.on_block_changed(p, target_id);
                    touched.push(p);
                }
                let chunks_ref = &self.chunks;
                self.energy
                    .refresh_multiblocks(|q| block_in_chunks(chunks_ref, q));
                self.remesh_positions(device, &touched);
                Ok(controller_pos)
            }
        }
    }

    /// Edits one block, notifies the energy/fluid/explosion systems, spawns item drops when
    /// breaking, and re-meshes the affected chunk (plus neighbours within light radius).
    /// Returns `true` if the block was actually modified.
    pub fn set_block(&mut self, device: &wgpu::Device, p: IVec3, id: BlockId) -> bool {
        let n = CHUNK_SIZE as i32;
        let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
        let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));

        let Some(old) = self
            .chunks
            .get(&coord)
            .map(|c| c.get_block(local.x, local.y, local.z))
        else {
            return false;
        };
        if old == id || (old == BEDROCK && id == AIR) {
            return false;
        }

        // If placing TNT next to Fire or Lava, immediately prime it!
        if id == TNT && ExplosionSystem::should_auto_ignite(p, |q| block_in_chunks(&self.chunks, q))
        {
            self.explosions.ignite_tnt(p, TNT_FUSE_TICKS);
            return true;
        }

        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.set_block(local.x, local.y, local.z, id);
            chunk.is_dirty = true;
        }

        if id == AIR && old != AIR && !is_fluid(old) && old != crate::voxel::chunk::FIRE {
            let center = block_center(p);
            self.drops.spawn(center, old, 1);
            for (stored_id, count) in self.energy.contents(p) {
                self.drops.spawn(center, stored_id, count);
            }
        }
        self.energy.on_block_changed(p, old, id);
        let chunks_ref = &self.chunks;
        let _ = self
            .energy
            .refresh_multiblocks(|q| block_in_chunks(chunks_ref, q));
        self.fluids.on_block_changed(p, id);
        self.explosions.on_block_changed(p, id);

        self.remesh_positions(device, &[p]);
        true
    }

    /// Samples `[R, G, B, Sunlight]` (`0.0..=15.0`) at world voxel `p` for dynamic entities/drops.
    pub fn light_at(&self, p: IVec3) -> [f32; 4] {
        let mut sun = 15.0f32;
        for y in (p.y + 1)..(CHUNK_SIZE as i32) {
            let b = self.block(IVec3::new(p.x, y, p.z));
            if crate::voxel::chunk::is_full_cube(b) {
                sun = 0.0;
                break;
            } else if crate::voxel::chunk::base_block_id(b) == crate::voxel::chunk::WATER {
                sun = (sun - 2.0).max(0.0);
            }
        }
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b_ch = 0.0f32;
        for dz in -4i32..=4 {
            for dy in -3i32..=3 {
                for dx in -4i32..=4 {
                    let dist = dx.abs() + dy.abs() + dz.abs();
                    if dist > 6 {
                        continue;
                    }
                    let q = p + IVec3::new(dx, dy, dz);
                    let id = self.block(q);
                    let base = crate::voxel::chunk::base_block_id(id);
                    let falloff = (14 - dist * 2).max(0) as f32;
                    match base {
                        crate::voxel::chunk::TORCH => {
                            r = r.max(falloff);
                            g = g.max((falloff - 2.0).max(0.0));
                            b_ch = b_ch.max((falloff - 7.0).max(0.0));
                        }
                        crate::voxel::chunk::LAVA | crate::voxel::chunk::FIRE => {
                            r = r.max(falloff);
                            g = g.max((falloff * 0.55).floor());
                            b_ch = b_ch.max((falloff * 0.15).floor());
                        }
                        _ if self.energy.is_machine_active(q) => {
                            r = r.max(falloff);
                            g = g.max((falloff * 0.5).floor());
                        }
                        _ => {}
                    }
                }
            }
        }
        [r, g, b_ch, sun]
    }

    /// Rebuilds the dynamic GPU mesh for all active item drops and flashing `PrimedTnt` entities.
    pub fn update_drops_mesh(&mut self, device: &wgpu::Device) {
        let items = self.drops.items();
        if items.is_empty() && self.explosions.primed.is_empty() {
            self.drops_mesh = None;
            return;
        }
        let (mut vertices, mut indices) = build_drops_mesh(items, |p| self.light_at(p));
        self.explosions.append_mesh(&mut vertices, &mut indices);
        if vertices.is_empty() || indices.is_empty() {
            self.drops_mesh = None;
            return;
        }
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("drops_vertex_buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("drops_index_buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.drops_mesh = Some(GpuChunkMesh {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            has_water: false,
        });
    }

    /// Greedy-meshes a chunk into separate opaque and translucent vertex/index buffers.
    fn build_mesh(&self, coord: IVec3) -> ChunkMeshData {
        let n = CHUNK_SIZE as i32;
        // Pad X/Z by 14 voxels (full torch/lava light flood-fill radius across chunk borders)
        // and Y by 2 voxels so fluid corner averaging and light flood-fill are 100% seamless.
        let pad_xz = 14i32;
        let pad_y = 2i32;
        let px = n + pad_xz * 2;
        let py = n + pad_y * 2;
        let pz = n + pad_xz * 2;
        let px_u = px as usize;
        let py_u = py as usize;
        let pz_u = pz as usize;
        let origin = coord * n;

        let mut cells = vec![AIR; px_u * py_u * pz_u];
        for z in 0..pz {
            for y in 0..py {
                for x in 0..px {
                    let wp = origin + IVec3::new(x - pad_xz, y - pad_y, z - pad_xz);
                    let mut b = self.get_block_opt(wp).unwrap_or(AIR);
                    if b != AIR {
                        if is_fluid(b) {
                            let lvl =
                                (self.get_fluid_level_clamped(wp.x, wp.y, wp.z) as u8).clamp(1, 8);
                            b = with_fluid_level(b, lvl);
                        } else {
                            let facing = self.get_meta_in_chunks(wp);
                            b = with_facing(b, facing);
                            if self.energy.is_machine_active(wp) {
                                b |= ACTIVE_MACHINE_FLAG;
                            }
                        }
                    }
                    let idx = (x as usize) + (y as usize) * px_u + (z as usize) * px_u * py_u;
                    cells[idx] = b;
                }
            }
        }

        let lights = compute_padded_light_rect(&cells, px, py, pz);

        mesh_chunk(
            origin,
            |x, y, z| {
                let (Some(ix), Some(iy), Some(iz)) = (
                    usize::try_from(x + pad_xz).ok().filter(|&v| v < px_u),
                    usize::try_from(y + pad_y).ok().filter(|&v| v < py_u),
                    usize::try_from(z + pad_xz).ok().filter(|&v| v < pz_u),
                ) else {
                    let wp = origin + IVec3::new(x, y, z);
                    return self.get_block_opt(wp).unwrap_or(AIR);
                };
                let idx = ix + iy * px_u + iz * px_u * py_u;
                cells.get(idx).copied().unwrap_or(AIR)
            },
            |x, y, z| {
                let (Some(ix), Some(iy), Some(iz)) = (
                    usize::try_from(x + pad_xz).ok().filter(|&v| v < px_u),
                    usize::try_from(y + pad_y).ok().filter(|&v| v < py_u),
                    usize::try_from(z + pad_xz).ok().filter(|&v| v < pz_u),
                ) else {
                    return 0;
                };
                let idx = ix + iy * px_u + iz * px_u * py_u;
                lights.get(idx).copied().unwrap_or(0)
            },
        )
    }

    fn upload_single(
        device: &wgpu::Device,
        map: &mut HashMap<IVec3, GpuChunkMesh>,
        coord: IVec3,
        data: MeshData,
        is_translucent_pass: bool,
    ) {
        if data.vertices.is_empty() || data.indices.is_empty() {
            map.remove(&coord);
            return;
        }
        let vertex_bytes = bytemuck::cast_slice(&data.vertices);
        let index_bytes = bytemuck::cast_slice(&data.indices);
        if vertex_bytes.is_empty() || index_bytes.is_empty() {
            log::warn!(
                "[World] Skipping zero-size WGPU buffer upload for chunk {:?}",
                coord
            );
            map.remove(&coord);
            return;
        }
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chunk_vertex_buffer"),
            contents: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chunk_index_buffer"),
            contents: index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        map.insert(
            coord,
            GpuChunkMesh {
                vertex_buffer,
                index_buffer,
                index_count: data.indices.len() as u32,
                has_water: is_translucent_pass,
            },
        );
    }

    fn upload(&mut self, device: &wgpu::Device, coord: IVec3, data: ChunkMeshData) {
        Self::upload_single(device, &mut self.opaque_meshes, coord, data.opaque, false);
        Self::upload_single(
            device,
            &mut self.translucent_meshes,
            coord,
            data.translucent,
            true,
        );
    }

    pub fn draw_opaque<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        player_pos: Vec3,
        render_distance_chunks: i32,
    ) {
        let n = CHUNK_SIZE as i32;
        let pcx = (player_pos.x as i32).div_euclid(n);
        let pcz = (player_pos.z as i32).div_euclid(n);
        let max_d = render_distance_chunks.max(1);

        for (coord, m) in &self.opaque_meshes {
            if m.index_count == 0 || (coord.x - pcx).abs() > max_d || (coord.z - pcz).abs() > max_d {
                continue;
            }
            pass.set_vertex_buffer(0, m.vertex_buffer.slice(..));
            pass.set_index_buffer(m.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..m.index_count, 0, 0..1);
        }
        if let Some(m) = &self.drops_mesh {
            if m.index_count > 0 {
                pass.set_vertex_buffer(0, m.vertex_buffer.slice(..));
                pass.set_index_buffer(m.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.index_count, 0, 0..1);
            }
        }
    }

    pub fn draw_translucent<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        player_pos: Vec3,
        render_distance_chunks: i32,
    ) {
        let n = CHUNK_SIZE as i32;
        let pcx = (player_pos.x as i32).div_euclid(n);
        let pcz = (player_pos.z as i32).div_euclid(n);
        let max_d = render_distance_chunks.max(1);

        for (coord, m) in &self.translucent_meshes {
            if !m.has_water
                || m.index_count == 0
                || (coord.x - pcx).abs() > max_d
                || (coord.z - pcz).abs() > max_d
            {
                continue;
            }
            pass.set_vertex_buffer(0, m.vertex_buffer.slice(..));
            pass.set_index_buffer(m.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..m.index_count, 0, 0..1);
        }
    }
}
