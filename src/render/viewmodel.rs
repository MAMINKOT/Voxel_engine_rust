// First-Person Viewmodel Renderer (`src/render/viewmodel.rs`):
//   • Renders the active hotbar block or item in the player's right hand in camera view space
//   • Base view-space offset: `[0.35, -0.28, 0.5]` (right +0.35, down -0.28, forward 0.5 m)
//   • Isometric rotation: `Yaw: -35°`, `Pitch: 25°`, `Roll: -15°`
//   • Walking bobbing: X/Y offset via `sin(walk_distance * 8.0) * 0.02`
//   • Blocks render as a miniature 3D cube with their native per-face textures from `BlockTextureArray`
//   • Tools, Lighter, Ingots, Dusts & Upgrades render as a flat 2D pixel-art sprite
//   • Pipeline runs with `depth_test: true` (`CompareFunction::LessEqual`) and `depth_write: false`
//     after world rendering, with foreground clip-depth scaling so the held item never clips into walls.

use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::camera::Camera;
use crate::render::pipeline::{vertex_buffer_layout, DEPTH_FORMAT};
use crate::render::postprocess::HDR_FORMAT;
use crate::render::texture::{procedural_item_icon, TEX_SIZE};
use crate::voxel::blocks::{
    block_face_emission, get_face_texture, texture_tint_color, BlockFace, NO_TEXTURE,
};
use crate::voxel::chunk::{
    base_block_id, block_face_color, is_cross_foliage, is_placeable, BlockId, AIR, FIRE, TORCH,
};
use crate::voxel::mesher::Vertex;

/// Camera view-space offset for the held item: `[right = 0.35, up = -0.28, forward_dist = 0.5]`.
pub const VIEWMODEL_OFFSET: [f32; 3] = [0.35, -0.28, 0.5];
pub const VIEWMODEL_YAW_DEG: f32 = -35.0;
pub const VIEWMODEL_PITCH_DEG: f32 = 25.0;
pub const VIEWMODEL_ROLL_DEG: f32 = -15.0;

const VIEWMODEL_SHADER_SRC: &str = r#"
struct ViewmodelUniform {
    mvp:         mat4x4<f32>,
    model_rot:   mat4x4<f32>,
    ambient_rgb: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> vm: ViewmodelUniform;

@group(1) @binding(0)
var shadow_map: texture_depth_2d;
@group(1) @binding(1)
var shadow_sampler: sampler_comparison;
@group(1) @binding(2)
var scene_depth_tex: texture_depth_2d;
@group(1) @binding(3)
var block_textures: texture_2d_array<f32>;
@group(1) @binding(4)
var block_sampler: sampler;

struct VertexInput {
    @location(0) position:  vec3<f32>,
    @location(1) normal:    vec3<f32>,
    @location(2) color:     vec3<f32>,
    @location(3) light:     vec4<f32>,
    @location(4) extra:     vec2<f32>,
    @location(5) uv:        vec2<f32>,
    @location(6) tex_layer: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0)       normal:        vec3<f32>,
    @location(1)       color:         vec3<f32>,
    @location(2)       uv:            vec2<f32>,
    @location(3) @interpolate(flat) tex_layer: u32,
    @location(4)       emission:      f32,
};

@vertex
fn vs_viewmodel(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let clip = vm.mvp * vec4<f32>(in.position, 1.0);
    // Keep viewmodel in the near foreground depth range so `depth_test: true` (`LessEqual`)
    // never clips the held block/tool into nearby world walls.
    out.clip_position = vec4<f32>(clip.xy, clip.z * 0.05, clip.w);
    out.normal = normalize((vm.model_rot * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color;
    out.uv = in.uv;
    out.tex_layer = in.tex_layer;
    out.emission = in.extra.y;
    return out;
}

@fragment
fn fs_viewmodel(in: VertexOutput) -> @location(0) vec4<f32> {
    var base_srgb = in.color;
    if in.tex_layer != 0xFFFFFFFFu {
        let safe_layer = min(in.tex_layer, 113u);
        let tex_sample = textureSampleLevel(
            block_textures,
            block_sampler,
            clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)),
            i32(safe_layer),
            0.0
        );
        if tex_sample.a < 0.1 {
            discard;
        }
        base_srgb = tex_sample.rgb * in.color;
    }

    let albedo = pow(max(base_srgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    let light_dir = normalize(vec3<f32>(-0.35, 0.85, 0.45));
    let ndotl = max(dot(normalize(in.normal), light_dir), 0.0);
    let shade = 0.48 + 0.52 * ndotl;
    let env_light = max(vm.ambient_rgb.rgb, vec3<f32>(0.18));
    let lit = albedo * shade * env_light + albedo * in.emission * 0.65;
    return vec4<f32>(lit, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ViewmodelUniform {
    mvp: [[f32; 4]; 4],
    model_rot: [[f32; 4]; 4],
    ambient_rgb: [f32; 4],
}

impl ViewmodelUniform {
    fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self) as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
    }
}

pub struct ViewmodelRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    cached_item: Option<BlockId>,
}

impl ViewmodelRenderer {
    pub fn new(device: &wgpu::Device, scene_env_bgl: &wgpu::BindGroupLayout) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewmodel_shader"),
            source: wgpu::ShaderSource::Wgsl(VIEWMODEL_SHADER_SRC.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewmodel_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let initial = ViewmodelUniform {
            mvp: Mat4::IDENTITY.to_cols_array_2d(),
            model_rot: Mat4::IDENTITY.to_cols_array_2d(),
            ambient_rgb: [1.0, 1.0, 1.0, 1.0],
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewmodel_uniform_buffer"),
            contents: initial.as_bytes(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewmodel_bind_group"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewmodel_pipeline_layout"),
            bind_group_layouts: &[&uniform_bgl, scene_env_bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("viewmodel_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_viewmodel",
                buffers: &[vertex_buffer_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_viewmodel",
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            // Requirement: `depth_test: true` (`LessEqual`), `depth_write: false`.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            cached_item: None,
        }
    }

    /// Updates the viewmodel mesh (when the active hotbar item changes) and uploads the
    /// camera-space transform (`[0.35, -0.28, 0.5]`, `Yaw: -35°`, `Pitch: 25°`, `Roll: -15°`,
    /// plus `sin(walk_distance * 8.0) * 0.02` walking bob).
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        selected_item: Option<BlockId>,
        walk_distance: f32,
        light_rgba: [f32; 4],
    ) {
        let item_id = selected_item.map(base_block_id).filter(|&id| id != AIR);
        if self.cached_item != item_id {
            self.cached_item = item_id;
            if let Some(id) = item_id {
                let (verts, indices) = build_viewmodel_mesh(id);
                if !indices.is_empty() {
                    let vb_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            verts.as_ptr() as *const u8,
                            verts.len() * std::mem::size_of::<Vertex>(),
                        )
                    };
                    let ib_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            indices.as_ptr() as *const u8,
                            indices.len() * std::mem::size_of::<u32>(),
                        )
                    };
                    self.vertex_buffer = Some(device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("viewmodel_vb"),
                            contents: vb_bytes,
                            usage: wgpu::BufferUsages::VERTEX,
                        },
                    ));
                    self.index_buffer = Some(device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("viewmodel_ib"),
                            contents: ib_bytes,
                            usage: wgpu::BufferUsages::INDEX,
                        },
                    ));
                    self.index_count = indices.len() as u32;
                } else {
                    self.index_count = 0;
                }
            } else {
                self.index_count = 0;
            }
        }

        if self.index_count == 0 {
            return;
        }

        let (bob_x, bob_y) = compute_walk_bob(walk_distance);
        let translation = Vec3::new(
            VIEWMODEL_OFFSET[0] + bob_x,
            VIEWMODEL_OFFSET[1] + bob_y,
            -VIEWMODEL_OFFSET[2], // right-handed view space: -Z is forward in front of camera
        );

        let rot_quat = Quat::from_euler(
            glam::EulerRot::YXZ,
            VIEWMODEL_YAW_DEG.to_radians(),
            VIEWMODEL_PITCH_DEG.to_radians(),
            VIEWMODEL_ROLL_DEG.to_radians(),
        );
        let model_rot = Mat4::from_quat(rot_quat);
        let model = Mat4::from_translation(translation) * model_rot;

        let proj = Mat4::perspective_rh(65.0_f32.to_radians(), camera.aspect, 0.05, 10.0);
        let mvp = proj * model;

        // Combine block RGB light and sky sunlight at the player's eye position
        let sun = (light_rgba[3] / 15.0).clamp(0.15, 1.0);
        let r = (light_rgba[0] / 15.0).max(sun);
        let g = (light_rgba[1] / 15.0).max(sun);
        let b = (light_rgba[2] / 15.0).max(sun);

        let uniform = ViewmodelUniform {
            mvp: mvp.to_cols_array_2d(),
            model_rot: model_rot.to_cols_array_2d(),
            ambient_rgb: [r, g, b, 1.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, uniform.as_bytes());
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, scene_env_bg: &'a wgpu::BindGroup) {
        if self.index_count == 0 {
            return;
        }
        let (Some(vb), Some(ib)) = (&self.vertex_buffer, &self.index_buffer) else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, scene_env_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

/// Viewmodel bobbing amplitude (`0.0` = static, rock-steady hand without camera shake).
pub const BOBBING_AMPLITUDE: f32 = 0.0;

/// Computes horizontal & vertical viewmodel bob displacement (disabled: `BOBBING_AMPLITUDE = 0.0`).
#[inline]
pub fn compute_walk_bob(walk_distance: f32) -> (f32, f32) {
    let bob = (walk_distance * 8.0).sin() * BOBBING_AMPLITUDE;
    let sway = (walk_distance * 4.0).sin() * BOBBING_AMPLITUDE;
    (sway, bob)
}

/// True if `id` should render as a miniature 3D cube in hand rather than a 2D sprite.
pub fn is_3d_block_viewmodel(id: BlockId) -> bool {
    let base = base_block_id(id);
    is_placeable(base) && base != TORCH && base != FIRE && !is_cross_foliage(base)
}

fn build_viewmodel_mesh(id: BlockId) -> (Vec<Vertex>, Vec<u32>) {
    if is_3d_block_viewmodel(id) {
        build_3d_cube_viewmodel(id)
    } else {
        build_2d_sprite_viewmodel(id)
    }
}

/// Builds a centered 3D cube (`[-0.125..0.125]^3`) using the block's native per-face textures.
fn build_3d_cube_viewmodel(id: BlockId) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let h = 0.125_f32;

    // 6 faces with outward CCW vertices: (BlockFace, axis, normal, [v0, v1, v2, v3])
    let faces: [(BlockFace, usize, [f32; 3], [[f32; 3]; 4]); 6] = [
        (
            BlockFace::PosY,
            1,
            [0.0, 1.0, 0.0],
            [
                [-h, h, -h],
                [-h, h, h],
                [h, h, h],
                [h, h, -h],
            ],
        ),
        (
            BlockFace::NegY,
            1,
            [0.0, -1.0, 0.0],
            [
                [-h, -h, h],
                [-h, -h, -h],
                [h, -h, -h],
                [h, -h, h],
            ],
        ),
        (
            BlockFace::PosZ,
            2,
            [0.0, 0.0, 1.0],
            [
                [-h, -h, h],
                [h, -h, h],
                [h, h, h],
                [-h, h, h],
            ],
        ),
        (
            BlockFace::NegZ,
            2,
            [0.0, 0.0, -1.0],
            [
                [h, -h, -h],
                [-h, -h, -h],
                [-h, h, -h],
                [h, h, -h],
            ],
        ),
        (
            BlockFace::PosX,
            0,
            [1.0, 0.0, 0.0],
            [
                [h, -h, h],
                [h, -h, -h],
                [h, h, -h],
                [h, h, h],
            ],
        ),
        (
            BlockFace::NegX,
            0,
            [-1.0, 0.0, 0.0],
            [
                [-h, -h, -h],
                [-h, -h, h],
                [-h, h, h],
                [-h, h, -h],
            ],
        ),
    ];

    let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    for (face, axis, normal, corners) in faces {
        let tex_layer = get_face_texture(id, face, false);
        let color = if tex_layer == NO_TEXTURE {
            block_face_color(id, axis)
        } else {
            texture_tint_color(id, axis)
        };
        let emission = block_face_emission(id, face, false);
        let base_idx = verts.len() as u32;
        for i in 0..4 {
            verts.push(Vertex {
                position: corners[i],
                normal,
                color,
                light: [15.0, 15.0, 15.0, 15.0],
                ao_and_flags: [1.0, emission],
                uv: uvs[i],
                tex_layer,
            });
        }
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }

    (verts, indices)
}

/// Builds a 2D pixel-art sprite in hand for tools (`LIGHTER`), upgrades, ingots, dusts, or flat sprites.
fn build_2d_sprite_viewmodel(id: BlockId) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // If the item has a native texture layer in `BlockTextureArray` (e.g. `Torch`, `Rose`, `Dandelion`, `TallGrass`),
    // render a double-sided textured 2D sprite card.
    let layer = get_face_texture(id, BlockFace::PosZ, false);
    if layer != NO_TEXTURE {
        let s = 0.14_f32;
        let z = 0.01_f32;
        let color = texture_tint_color(id, 2);
        let emission = block_face_emission(id, BlockFace::PosZ, false);

        // Front quad (+Z)
        let front = [[-s, -s, z], [s, -s, z], [s, s, z], [-s, s, z]];
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let base_f = verts.len() as u32;
        for i in 0..4 {
            verts.push(Vertex {
                position: front[i],
                normal: [0.0, 0.0, 1.0],
                color,
                light: [15.0; 4],
                ao_and_flags: [1.0, emission],
                uv: uvs[i],
                tex_layer: layer,
            });
        }
        indices.extend_from_slice(&[base_f, base_f + 1, base_f + 2, base_f, base_f + 2, base_f + 3]);

        // Back quad (-Z)
        let back = [[s, -s, -z], [-s, -s, -z], [-s, s, -z], [s, s, -z]];
        let base_b = verts.len() as u32;
        for i in 0..4 {
            verts.push(Vertex {
                position: back[i],
                normal: [0.0, 0.0, -1.0],
                color,
                light: [15.0; 4],
                ao_and_flags: [1.0, emission],
                uv: uvs[i],
                tex_layer: layer,
            });
        }
        indices.extend_from_slice(&[base_b, base_b + 1, base_b + 2, base_b, base_b + 2, base_b + 3]);
        return (verts, indices);
    }

    // Otherwise build a 2D pixel-art sprite from the 16x16 `procedural_item_icon(id)`
    let img = procedural_item_icon(id);
    let size = 0.24_f32;
    let pix = size / TEX_SIZE as f32;
    let half = size * 0.5;
    let z = 0.012_f32;

    for py in 0..TEX_SIZE {
        for px in 0..TEX_SIZE {
            let rgba = img.get_pixel(px, py).0;
            if rgba[3] < 32 {
                continue;
            }
            let color = [
                rgba[0] as f32 / 255.0,
                rgba[1] as f32 / 255.0,
                rgba[2] as f32 / 255.0,
            ];
            let x0 = -half + px as f32 * pix;
            let x1 = x0 + pix;
            let y1 = half - py as f32 * pix;
            let y0 = y1 - pix;

            // Front face (+Z)
            let b0 = verts.len() as u32;
            for p in [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]] {
                verts.push(Vertex {
                    position: p,
                    normal: [0.0, 0.0, 1.0],
                    color,
                    light: [15.0; 4],
                    ao_and_flags: [1.0, 0.0],
                    uv: [0.0, 0.0],
                    tex_layer: NO_TEXTURE,
                });
            }
            indices.extend_from_slice(&[b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3]);

            // Back face (-Z)
            let b1 = verts.len() as u32;
            for p in [[x1, y0, -z], [x0, y0, -z], [x0, y1, -z], [x1, y1, -z]] {
                verts.push(Vertex {
                    position: p,
                    normal: [0.0, 0.0, -1.0],
                    color,
                    light: [15.0; 4],
                    ao_and_flags: [1.0, 0.0],
                    uv: [0.0, 0.0],
                    tex_layer: NO_TEXTURE,
                });
            }
            indices.extend_from_slice(&[b1, b1 + 1, b1 + 2, b1, b1 + 2, b1 + 3]);
        }
    }

    (verts, indices)
}
