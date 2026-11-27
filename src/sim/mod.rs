// Headless Simulation Core (20 TPS FixedUpdate, zero dependencies on `wgpu`, `winit`, or `egui`).
//
// Owns:
//   • `ServerWorld`: headless voxel chunk storage, energy network, fluid cellular automaton,
//     multiblock validators, and explosion system
//   • `ClientAction` & `WorldEvent`: asynchronous `std::sync::mpsc` action/event queues decoupling
//     client frame rendering from the 20 TPS (50 ms/tick) simulation loop

pub mod energy_net;
pub mod explosions;
pub mod machines;
pub mod multiblock;

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};

use glam::{IVec2, IVec3, Vec3};

use crate::inventory::ItemStack;
use crate::sim::energy_net::{EnergyNetwork, TICK_DT};
use crate::sim::explosions::{ExplosionSystem, TNT_FUSE_TICKS};
use crate::sim::multiblock::PrimitiveBlastFurnace;
use crate::voxel::chunk::{
    BlockId, Chunk, AIR, BEDROCK, CHUNK_SIZE, LAVA, TNT,
};
use crate::voxel::fluid::FluidSimulator;

/// Inbound commands sent from the Client/UI thread to the Headless Simulation Core.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum ClientAction {
    PlaceBlock {
        pos: IVec3,
        block_id: u16,
        facing: u8,
    },
    BreakBlock {
        pos: IVec3,
    },
    InteractMachine {
        pos: IVec3,
    },
    TransferItem {
        from_slot: usize,
        to_slot: usize,
        count: u16,
    },
}

/// Outbound notifications emitted by the Headless Simulation Core back to the Client renderer/UI.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub enum WorldEvent {
    BlockChanged {
        pos: IVec3,
        new_block: u16,
    },
    ChunkDirty {
        chunk_pos: IVec2,
    },
    MachineSync {
        pos: IVec3,
        progress: f32,
        energy: u64,
        recipe_active: bool,
    },
    InventoryUpdated {
        entity_or_pos: IVec3,
        slots: Vec<Option<ItemStack>>,
    },
}

/// Paired `mpsc` channels connecting the Client renderer/UI to the Simulation core.
#[allow(dead_code)]
pub struct SimulationBus {
    pub action_tx: Sender<ClientAction>,
    pub action_rx: Receiver<ClientAction>,
    pub event_tx: Sender<WorldEvent>,
    pub event_rx: Receiver<WorldEvent>,
}

#[allow(dead_code)]
impl SimulationBus {
    pub fn new() -> Self {
        let (action_tx, action_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        Self {
            action_tx,
            action_rx,
            event_tx,
            event_rx,
        }
    }
}

/// Pure headless simulation world (zero GPU buffers, zero window/UI handles).
#[allow(dead_code)]
pub struct ServerWorld {
    pub chunks: HashMap<IVec3, Chunk>,
    pub energy: EnergyNetwork,
    pub fluids: FluidSimulator,
    pub explosions: ExplosionSystem,
    pub tick_accum: f32,
}

#[allow(dead_code)]
impl ServerWorld {
    pub fn new() -> Self {
        Self {
            chunks: HashMap::new(),
            energy: EnergyNetwork::new(),
            fluids: FluidSimulator::new(),
            explosions: ExplosionSystem::new(),
            tick_accum: 0.0,
        }
    }

    pub fn block_opt(&self, p: IVec3) -> Option<BlockId> {
        let n = CHUNK_SIZE as i32;
        let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
        if coord.y < 0 {
            return Some(BEDROCK);
        }
        if coord.y > 0 {
            return if self.chunks.contains_key(&IVec3::new(coord.x, 0, coord.z)) {
                Some(AIR)
            } else {
                None
            };
        }
        self.chunks.get(&coord).map(|c| {
            c.get_block(
                p.x.rem_euclid(n),
                p.y.rem_euclid(n),
                p.z.rem_euclid(n),
            )
        })
    }

    pub fn block(&self, p: IVec3) -> BlockId {
        self.block_opt(p).unwrap_or(AIR)
    }

    pub fn set_block_headless(&mut self, p: IVec3, id: BlockId, facing: u8) -> bool {
        let n = CHUNK_SIZE as i32;
        let coord = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
        let local = IVec3::new(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n));
        let chunk = self.chunks.entry(coord).or_insert_with(Chunk::new);
        let old = chunk.get_block(local.x, local.y, local.z);
        if old == id || (old == BEDROCK && id == AIR) {
            return false;
        }
        chunk.set_block(local.x, local.y, local.z, id);
        chunk.set_meta(local.x, local.y, local.z, facing & 0x03);
        chunk.is_dirty = true;

        self.energy.set_machine_facing(p, facing);
        self.energy.on_block_changed(p, old, id);
        self.fluids.on_block_changed(p, id);
        self.explosions.on_block_changed(p, id);

        let chunks_ref = &self.chunks;
        self.energy.refresh_multiblocks(|q| {
            let c = IVec3::new(q.x.div_euclid(n), q.y.div_euclid(n), q.z.div_euclid(n));
            chunks_ref
                .get(&c)
                .map(|ch| ch.get_block(q.x.rem_euclid(n), q.y.rem_euclid(n), q.z.rem_euclid(n)))
                .unwrap_or(AIR)
        });
        true
    }

    pub fn check_blast_furnace_structure(&self, controller_pos: IVec3, facing: u8) -> bool {
        let bf = PrimitiveBlastFurnace::default();
        bf.check_structure(controller_pos, facing, |p| self.block(p))
    }

    /// Drains queued `ClientAction`s and advances the headless simulation at a fixed 20 TPS
    /// (`50 ms` per tick), pushing resulting `WorldEvent`s onto `event_tx`.
    pub fn fixed_update(
        &mut self,
        dt_secs: f32,
        player_center: Vec3,
        action_rx: &Receiver<ClientAction>,
        event_tx: &Sender<WorldEvent>,
    ) {
        let n = CHUNK_SIZE as i32;
        let mut dirty_chunks: HashSet<IVec2> = HashSet::new();

        while let Ok(action) = action_rx.try_recv() {
            match action {
                ClientAction::PlaceBlock {
                    pos,
                    block_id,
                    facing,
                } => {
                    if self.set_block_headless(pos, block_id, facing) {
                        let _ = event_tx.send(WorldEvent::BlockChanged {
                            pos,
                            new_block: block_id,
                        });
                        dirty_chunks.insert(IVec2::new(pos.x.div_euclid(n), pos.z.div_euclid(n)));
                    }
                }
                ClientAction::BreakBlock { pos } => {
                    if self.set_block_headless(pos, AIR, 0) {
                        let _ = event_tx.send(WorldEvent::BlockChanged {
                            pos,
                            new_block: AIR,
                        });
                        dirty_chunks.insert(IVec2::new(pos.x.div_euclid(n), pos.z.div_euclid(n)));
                    }
                }
                ClientAction::InteractMachine { pos } => {
                    let active = self.energy.is_machine_active(pos);
                    let _ = event_tx.send(WorldEvent::MachineSync {
                        pos,
                        progress: 0.0,
                        energy: 0,
                        recipe_active: active,
                    });
                }
                ClientAction::TransferItem { .. } => {
                    let _ = event_tx.send(WorldEvent::InventoryUpdated {
                        entity_or_pos: IVec3::ZERO,
                        slots: Vec::new(),
                    });
                }
            }
        }

        self.tick_accum += dt_secs;
        while self.tick_accum >= TICK_DT {
            self.tick_accum -= TICK_DT;

            let chunks_ref = &self.chunks;
            let changed = self.energy.tick_with_world(|p| {
                let c = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
                chunks_ref
                    .get(&c)
                    .map(|ch| {
                        ch.get_block(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n))
                    })
                    .unwrap_or(AIR)
            });
            for pos in changed {
                dirty_chunks.insert(IVec2::new(pos.x.div_euclid(n), pos.z.div_euclid(n)));
                let _ = event_tx.send(WorldEvent::MachineSync {
                    pos,
                    progress: 0.0,
                    energy: 0,
                    recipe_active: self.energy.is_machine_active(pos),
                });
            }

            let chunks_ref = &self.chunks;
            let fluid_edits = self.fluids.tick(|p| {
                let c = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
                chunks_ref.get(&c).map(|ch| {
                    ch.get_block(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n))
                })
            });
            for (pos, new_id) in fluid_edits {
                self.set_block_headless(pos, new_id, 0);
                let _ = event_tx.send(WorldEvent::BlockChanged {
                    pos,
                    new_block: new_id,
                });
                dirty_chunks.insert(IVec2::new(pos.x.div_euclid(n), pos.z.div_euclid(n)));
                if new_id == LAVA {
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
                            self.set_block_headless(np, AIR, 0);
                            self.explosions.ignite_tnt(np, TNT_FUSE_TICKS);
                            dirty_chunks.insert(IVec2::new(np.x.div_euclid(n), np.z.div_euclid(n)));
                        }
                    }
                }
            }

            let chunks_ref = &self.chunks;
            let (fire_changes, detonations) =
                self.explosions.tick(player_center, |p| {
                    let c = IVec3::new(p.x.div_euclid(n), p.y.div_euclid(n), p.z.div_euclid(n));
                    chunks_ref
                        .get(&c)
                        .map(|ch| {
                            ch.get_block(p.x.rem_euclid(n), p.y.rem_euclid(n), p.z.rem_euclid(n))
                        })
                        .unwrap_or(AIR)
                });
            for (pos, new_id) in fire_changes {
                if self.set_block_headless(pos, new_id, 0) {
                    dirty_chunks.insert(IVec2::new(pos.x.div_euclid(n), pos.z.div_euclid(n)));
                }
            }
            for det in detonations {
                for (bp, _) in det.destroyed_blocks {
                    if self.set_block_headless(bp, AIR, 0) {
                        dirty_chunks.insert(IVec2::new(bp.x.div_euclid(n), bp.z.div_euclid(n)));
                    }
                }
            }
        }

        for cp in dirty_chunks {
            let _ = event_tx.send(WorldEvent::ChunkDirty { chunk_pos: cp });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::chunk::MACERATOR;

    #[test]
    fn headless_server_world_processes_client_actions_and_emits_world_events() {
        let mut server = ServerWorld::new();
        let bus = SimulationBus::new();
        let pos = IVec3::new(4, 10, 4);

        bus.action_tx
            .send(ClientAction::PlaceBlock {
                pos,
                block_id: MACERATOR,
                facing: 2,
            })
            .unwrap();

        server.fixed_update(0.05, Vec3::ZERO, &bus.action_rx, &bus.event_tx);

        assert_eq!(server.block(pos), MACERATOR);
        let mut saw_block_changed = false;
        let mut saw_chunk_dirty = false;
        while let Ok(ev) = bus.event_rx.try_recv() {
            match ev {
                WorldEvent::BlockChanged {
                    pos: p,
                    new_block: id,
                } if p == pos && id == MACERATOR => {
                    saw_block_changed = true;
                }
                WorldEvent::ChunkDirty { chunk_pos } if chunk_pos == IVec2::new(0, 0) => {
                    saw_chunk_dirty = true;
                }
                _ => {}
            }
        }
        assert!(saw_block_changed);
        assert!(saw_chunk_dirty);
    }
}
