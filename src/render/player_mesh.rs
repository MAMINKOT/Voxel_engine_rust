// 3D Voxel Player Body Mesh (`0.6 x 1.8 x 0.6` m) for:
//   1. First-person body visibility when looking down (`pitch < 0`): renders torso, shoulders/arms,
//      and animated walking legs below the camera eyes (`y + 1.62`).
//   2. Dynamic sun shadow casting in `sun_shadow_pass`: renders the complete player silhouette
//      (legs + torso + arms + head) into the 2048x2048 directional shadow map.

use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::voxel::blocks::NO_TEXTURE;
use crate::voxel::mesher::Vertex;

const MAX_PLAYER_VERTS: usize = 6 * 4 * 6; // 6 boxes * 6 faces * 4 vertices = 144 vertices
const BODY_BOX_COUNT: usize = 5; // Left Leg, Right Leg, Torso, Left Arm, Right Arm (drawn in 1st-person)
const FULL_BOX_COUNT: usize = 6; // + Head (drawn in shadow pass)

pub struct PlayerMeshRenderer {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    body_index_count: u32,
    full_index_count: u32,
}

impl PlayerMeshRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let initial_verts = vec![
            Vertex {
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 3],
                light: [15.0; 4],
                ao_and_flags: [1.0, 0.0],
                uv: [0.0; 2],
                tex_layer: NO_TEXTURE,
            };
            MAX_PLAYER_VERTS
        ];
        let mut indices = Vec::with_capacity(FULL_BOX_COUNT * 36);
        for box_idx in 0..(FULL_BOX_COUNT as u32) {
            for face_idx in 0..6u32 {
                let base = (box_idx * 6 + face_idx) * 4;
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        let vb_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                initial_verts.as_ptr() as *const u8,
                initial_verts.len() * std::mem::size_of::<Vertex>(),
            )
        };
        let ib_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                indices.as_ptr() as *const u8,
                indices.len() * std::mem::size_of::<u32>(),
            )
        };

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("player_mesh_vb"),
            contents: vb_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("player_mesh_ib"),
            contents: ib_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            vertex_buffer,
            index_buffer,
            body_index_count: (BODY_BOX_COUNT * 36) as u32,
            full_index_count: (FULL_BOX_COUNT * 36) as u32,
        }
    }

    /// Rebuilds the player's world-space vertices at `feet_pos` oriented by `yaw` (radians),
    /// with subtle leg/arm stride animation driven by `walk_distance`.
    pub fn update(
        &self,
        queue: &wgpu::Queue,
        feet_pos: Vec3,
        yaw: f32,
        walk_distance: f32,
        light_rgba: [f32; 4],
    ) {
        let verts = build_player_vertices(feet_pos, yaw, walk_distance, light_rgba);
        let vb_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                verts.as_ptr() as *const u8,
                verts.len() * std::mem::size_of::<Vertex>(),
            )
        };
        queue.write_buffer(&self.vertex_buffer, 0, vb_bytes);
    }

    /// Renders the complete player mesh (legs + torso + arms + head) into the directional shadow map.
    pub fn draw_shadow<'a>(&'a self, shadow_pass: &mut wgpu::RenderPass<'a>) {
        shadow_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        shadow_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        shadow_pass.draw_indexed(0..self.full_index_count, 0, 0..1);
    }

    /// Renders the lower body (legs + torso + arms, excluding the head) in the first-person opaque pass
    /// so looking down (`pitch < 0`) shows the player's torso, shoulders, and legs.
    pub fn draw_first_person<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.body_index_count, 0, 0..1);
    }
}

/// Builds all 6 articulated boxes (`Left Leg`, `Right Leg`, `Torso`, `Left Arm`, `Right Arm`, `Head`)
/// inside the `0.6 x 1.8 x 0.6` player bounding box in world coordinates.
///
/// Local coordinate frame around `feet_pos`:
///   • `forward` = `(cos(yaw), 0, sin(yaw))`
///   • `right`   = `(-sin(yaw), 0, cos(yaw))`
///   • `up`      = `(0, 1, 0)`
pub fn build_player_vertices(
    feet_pos: Vec3,
    yaw: f32,
    walk_distance: f32,
    light_rgba: [f32; 4],
) -> Vec<Vertex> {
    let (sin_y, cos_y) = yaw.sin_cos();
    let fwd = Vec3::new(cos_y, 0.0, sin_y);
    let right = Vec3::new(-sin_y, 0.0, cos_y);

    // Subtle stride offset along `fwd` for legs and arms during walking
    let stride = (walk_distance * 3.2).sin() * 0.08;

    let leg_color = [0.18, 0.28, 0.48];   // Industrial denim trousers
    let torso_color = [0.20, 0.52, 0.60]; // Engineer teal-blue jacket
    let arm_color = [0.24, 0.56, 0.64];   // Jacket sleeves
    let head_color = [0.76, 0.58, 0.44];  // Head (shadow silhouette)

    // Slightly shift the lower body forward (+0.04m) so looking down at pitch < 0 gives a natural
    // view of the chest, shoulders, and legs without clipping into the near plane (0.1m).
    let body_fwd_bias = 0.04_f32;

    // Each box is specified in local `(right_min..right_max, y_min..y_max, fwd_min..fwd_max)`:
    let boxes: [([f32; 2], [f32; 2], [f32; 2], [f32; 3]); FULL_BOX_COUNT] = [
        // 1. Left Leg (Y: 0.0 .. 0.90)
        (
            [-0.22, -0.02],
            [0.0, 0.90],
            [-0.11 + body_fwd_bias + stride, 0.11 + body_fwd_bias + stride],
            leg_color,
        ),
        // 2. Right Leg (Y: 0.0 .. 0.90)
        (
            [0.02, 0.22],
            [0.0, 0.90],
            [-0.11 + body_fwd_bias - stride, 0.11 + body_fwd_bias - stride],
            leg_color,
        ),
        // 3. Torso (Y: 0.88 .. 1.42)
        (
            [-0.22, 0.22],
            [0.88, 1.42],
            [-0.11 + body_fwd_bias, 0.11 + body_fwd_bias],
            torso_color,
        ),
        // 4. Left Arm (Y: 0.86 .. 1.42)
        (
            [-0.32, -0.22],
            [0.86, 1.42],
            [-0.10 + body_fwd_bias - stride * 0.6, 0.10 + body_fwd_bias - stride * 0.6],
            arm_color,
        ),
        // 5. Right Arm (Y: 0.86 .. 1.42)
        (
            [0.22, 0.32],
            [0.86, 1.42],
            [-0.10 + body_fwd_bias + stride * 0.6, 0.10 + body_fwd_bias + stride * 0.6],
            arm_color,
        ),
        // 6. Head (Y: 1.42 .. 1.80, rendered only in the directional shadow pass)
        (
            [-0.20, 0.20],
            [1.42, 1.80],
            [-0.20, 0.20],
            head_color,
        ),
    ];

    let mut verts = Vec::with_capacity(MAX_PLAYER_VERTS);
    for (rx, ry, rf, color) in boxes {
        append_oriented_box(&mut verts, feet_pos, right, fwd, rx, ry, rf, color, light_rgba);
    }
    verts
}

#[allow(clippy::too_many_arguments)]
fn append_oriented_box(
    verts: &mut Vec<Vertex>,
    origin: Vec3,
    right: Vec3,
    fwd: Vec3,
    rx: [f32; 2],
    ry: [f32; 2],
    rf: [f32; 2],
    color: [f32; 3],
    light: [f32; 4],
) {
    let to_world = |r: f32, y: f32, f: f32| -> [f32; 3] {
        (origin + right * r + Vec3::Y * y + fwd * f).to_array()
    };

    // Note: In a right-handed frame where `fwd = (cos, 0, sin)` and `right = (-sin, 0, cos)`,
    // `right × Y = -fwd`, so `(right, Y, -fwd)` is right-handed.
    // Let's use `back = -fwd` as local +Z so CCW winding matches world space!
    let b0 = -rf[1]; // front-most (more +fwd)
    let b1 = -rf[0]; // back-most (more -fwd)
    let pt = |r: f32, y: f32, b: f32| -> [f32; 3] { to_world(r, y, -b) };

    let n_up = [0.0, 1.0, 0.0];
    let n_dn = [0.0, -1.0, 0.0];
    let n_back = (-fwd).to_array();
    let n_front = fwd.to_array();
    let n_right = right.to_array();
    let n_left = (-right).to_array();

    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // Top (+Y)
        (
            n_up,
            [
                pt(rx[0], ry[1], b0),
                pt(rx[0], ry[1], b1),
                pt(rx[1], ry[1], b1),
                pt(rx[1], ry[1], b0),
            ],
        ),
        // Bottom (-Y)
        (
            n_dn,
            [
                pt(rx[0], ry[0], b1),
                pt(rx[0], ry[0], b0),
                pt(rx[1], ry[0], b0),
                pt(rx[1], ry[0], b1),
            ],
        ),
        // Back (+B = -fwd)
        (
            n_back,
            [
                pt(rx[0], ry[0], b1),
                pt(rx[1], ry[0], b1),
                pt(rx[1], ry[1], b1),
                pt(rx[0], ry[1], b1),
            ],
        ),
        // Front (-B = +fwd)
        (
            n_front,
            [
                pt(rx[1], ry[0], b0),
                pt(rx[0], ry[0], b0),
                pt(rx[0], ry[1], b0),
                pt(rx[1], ry[1], b0),
            ],
        ),
        // Right (+R)
        (
            n_right,
            [
                pt(rx[1], ry[0], b1),
                pt(rx[1], ry[0], b0),
                pt(rx[1], ry[1], b0),
                pt(rx[1], ry[1], b1),
            ],
        ),
        // Left (-R)
        (
            n_left,
            [
                pt(rx[0], ry[0], b0),
                pt(rx[0], ry[0], b1),
                pt(rx[0], ry[1], b1),
                pt(rx[0], ry[1], b0),
            ],
        ),
    ];

    for (normal, corners) in faces {
        for corner in corners {
            verts.push(Vertex {
                position: corner,
                normal,
                color,
                light,
                ao_and_flags: [0.92, 0.0],
                uv: [0.0, 0.0],
                tex_layer: NO_TEXTURE,
            });
        }
    }
}
