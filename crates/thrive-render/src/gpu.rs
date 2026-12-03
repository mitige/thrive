#![forbid(unsafe_code)]

//! Decoupled headless `wgpu 30.0.2` renderer (`compatible_surface: None`) with
//! exact perceptual-luminance `OKLab` monochrome shader (`a = 0, b = 0`), optional
//! color 3D mode, cognitive wireframe overlays, and double-buffered `MAP_READ | COPY_DST`
//! zero-alloc RGBA8 readback ring (capped at `1280×720`).

use crate::mesh::{LineVertex, SceneGeometry, SolidVertex};
use crate::scene::RenderSceneSnapshot;
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use thrive_math::{Mat4, Vec3, sim_to_render_dir, sim_to_render_pos};

pub const MAX_RENDER_WIDTH: u32 = 1280;
pub const MAX_RENDER_HEIGHT: u32 = 720;
const MIN_RENDER_WIDTH: u32 = 64;
const MIN_RENDER_HEIGHT: u32 = 64;

const INITIAL_SOLID_VERT_CAP: usize = 8192;
const INITIAL_SOLID_IDX_CAP: usize = 16384;
const INITIAL_LINE_VERT_CAP: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    key_dir: [f32; 4],
    /// `[monochrome_mode (1.0/0.0), dark_theme (1.0/0.0), fog_density, pad]`
    mode: [f32; 4],
}

/// Selected graphics backend metadata for diagnostics and UI telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RendererBackendInfo {
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
    pub is_hardware_gpu: bool,
}

struct ReadbackPending {
    rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    sub_idx: wgpu::SubmissionIndex,
}

const WGSL_SHADER: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    key_dir: vec4<f32>,
    mode: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_frame: FrameUniforms;

struct SolidIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct SolidOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if x <= 0.04045 {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if x <= 0.0031308 {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.x),
        srgb_to_linear_ch(rgb.y),
        srgb_to_linear_ch(rgb.z),
    );
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.x),
        linear_to_srgb_ch(rgb.y),
        linear_to_srgb_ch(rgb.z),
    );
}

// Exact Björn Ottosson OKLab perceptual lightness L with strict zero chroma (a = 0, b = 0).
fn linear_rgb_to_oklab_zero_chroma_srgb(lin: vec3<f32>) -> vec3<f32> {
    let c = max(lin, vec3<f32>(0.0));
    let l = 0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z;
    let m = 0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z;
    let s = 0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z;

    let l_ = pow(max(l, 0.0), 1.0 / 3.0);
    let m_ = pow(max(m, 0.0), 1.0 / 3.0);
    let s_ = pow(max(s, 0.0), 1.0 / 3.0);

    // OKLab L with a = 0.0, b = 0.0 -> inverse LMS has l = m = s = L^3 -> linear R = G = B = L^3.
    let L = clamp(0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_, 0.0, 1.0);
    let gray_lin = L * L * L;
    let gray_srgb = linear_to_srgb_ch(gray_lin);
    return vec3<f32>(gray_srgb, gray_srgb, gray_srgb);
}

@vertex
fn vs_solid(v: SolidIn) -> SolidOut {
    var out: SolidOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.world_n = v.normal;
    out.color = v.color;
    return out;
}

@fragment
fn fs_solid(in: SolidOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_n);
    let light_dir = normalize(u_frame.key_dir.xyz);
    let view_dir = normalize(u_frame.eye_pos.xyz - in.world_pos);
    let half_vec = normalize(light_dir + view_dir);

    let ndl = max(dot(n, light_dir), 0.0);
    let fill = max(dot(n, normalize(vec3<f32>(-0.45, 0.35, -0.82))), 0.0);
    let spec = pow(max(dot(n, half_vec), 0.0), 32.0) * 0.28;
    let hemi = 0.26 + 0.20 * (0.5 + 0.5 * n.y);

    let base_lin = srgb_to_linear(in.color.rgb);
    var lit_lin = base_lin * (hemi + 0.85 * ndl + 0.28 * fill) + vec3<f32>(spec);

    // Subtle atmospheric depth fog toward backdrop luminance
    let dist = length(u_frame.eye_pos.xyz - in.world_pos);
    let fog_t = 1.0 - exp(-dist * u_frame.mode.z);
    let is_dark = u_frame.mode.y > 0.5;
    let fog_lin = select(vec3<f32>(0.86, 0.86, 0.86), vec3<f32>(0.012, 0.014, 0.018), is_dark);
    lit_lin = mix(lit_lin, fog_lin, clamp(fog_t, 0.0, 0.65));

    // Soft filmic compression
    let mapped_lin = lit_lin / (lit_lin + vec3<f32>(0.55));
    var out_rgb: vec3<f32>;
    if u_frame.mode.x > 0.5 {
        out_rgb = linear_rgb_to_oklab_zero_chroma_srgb(mapped_lin);
    } else {
        out_rgb = linear_to_srgb(mapped_lin);
    }
    return vec4<f32>(out_rgb, clamp(in.color.a, 0.0, 1.0));
}

@vertex
fn vs_line(v: LineIn) -> LineOut {
    var out: LineOut;
    out.clip_pos = u_frame.view_proj * vec4<f32>(v.pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    var out_rgb = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if u_frame.mode.x > 0.5 {
        let lin = srgb_to_linear(out_rgb);
        out_rgb = linear_rgb_to_oklab_zero_chroma_srgb(lin);
        // In monochrome light theme, invert bright architectural wireframe lines to crisp dark ink.
        if u_frame.mode.y <= 0.5 {
            let inv = clamp(1.0 - out_rgb.x * 0.85, 0.08, 0.88);
            out_rgb = vec3<f32>(inv, inv, inv);
        }
    }
    return vec4<f32>(out_rgb, clamp(in.color.a, 0.0, 1.0));
}
"#;

fn is_software_adapter(info: &wgpu::AdapterInfo) -> bool {
    if info.device_type == wgpu::DeviceType::Cpu {
        return true;
    }
    let name = info.name.to_ascii_lowercase();
    name.contains("llvmpipe")
        || name.contains("lavapipe")
        || name.contains("swiftshader")
        || name.contains("software")
}

fn clamp_dimensions(width: u32, height: u32) -> (u32, u32) {
    let w = (width.clamp(MIN_RENDER_WIDTH, MAX_RENDER_WIDTH) / 2 * 2).max(MIN_RENDER_WIDTH);
    let h = (height.clamp(MIN_RENDER_HEIGHT, MAX_RENDER_HEIGHT) / 2 * 2).max(MIN_RENDER_HEIGHT);
    (w, h)
}

fn padded_row_bytes(width: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (width * 4).div_ceil(align) * align
}

/// Decoupled headless `wgpu 30.0.2` 3D renderer with double-buffered staging readback.
pub struct HeadlessRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    backend_info: RendererBackendInfo,

    width: u32,
    height: u32,
    padded_bytes_per_row: u32,

    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    readback_bufs: [wgpu::Buffer; 2],
    readback_in_flight: [Option<ReadbackPending>; 2],
    readback_write_slot: usize,
    pipelined_readback: bool,
    pipelined_primed: bool,

    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    solid_pipe: wgpu::RenderPipeline,
    line_pipe: wgpu::RenderPipeline,

    solid_vbuf: wgpu::Buffer,
    solid_vbuf_cap: usize,
    solid_ibuf: wgpu::Buffer,
    solid_ibuf_cap: usize,
    line_vbuf: wgpu::Buffer,
    line_vbuf_cap: usize,

    geometry: SceneGeometry,
}

impl HeadlessRenderer {
    /// Initializes a decoupled headless `wgpu 30.0.2` instance (`compatible_surface: None`).
    ///
    /// Rejects software Vulkan (`llvmpipe`/`lavapipe`) whenever `THRIVE_REQUIRE_CUDA=1`
    /// OR whenever a hardware discrete/integrated GPU is present.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let require_hw = std::env::var("THRIVE_REQUIRE_CUDA").ok().as_deref() == Some("1");
        let (width, height) = clamp_dimensions(width, height);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapters = pollster::block_on(
            instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::GL),
        );

        let mut best_hw: Option<(i32, wgpu::Adapter)> = None;
        let mut fallback_sw: Option<wgpu::Adapter> = None;

        for adapter in adapters {
            let info = adapter.get_info();
            if is_software_adapter(&info) {
                if fallback_sw.is_none() {
                    fallback_sw = Some(adapter);
                }
                continue;
            }
            let score = match (info.backend, info.device_type) {
                (wgpu::Backend::Vulkan, wgpu::DeviceType::DiscreteGpu) => 100,
                (wgpu::Backend::Vulkan, wgpu::DeviceType::IntegratedGpu) => 80,
                (wgpu::Backend::Vulkan, _) => 60,
                (_, wgpu::DeviceType::DiscreteGpu) => 50,
                (_, wgpu::DeviceType::IntegratedGpu) => 40,
                _ => 20,
            };
            if best_hw.as_ref().is_none_or(|(s, _)| score > *s) {
                best_hw = Some((score, adapter));
            }
        }

        let adapter = if let Some((_, hw)) = best_hw {
            hw
        } else if require_hw {
            bail!(
                "thrive-render: THRIVE_REQUIRE_CUDA=1 forbids software Vulkan (llvmpipe/lavapipe) and no hardware GPU adapter was found"
            );
        } else if let Some(sw) = fallback_sw {
            let info = sw.get_info();
            eprintln!(
                "thrive-render: no hardware GPU detected in headless environment; falling back to {:?} ({})",
                info.backend, info.name
            );
            sw
        } else {
            // Final attempt via standard request_adapter in case enumerate_adapters missed a backend.
            let candidate = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .context("thrive-render: no compatible headless wgpu adapter available")?;
            if require_hw && is_software_adapter(&candidate.get_info()) {
                bail!("thrive-render: THRIVE_REQUIRE_CUDA=1 rejected software adapter {}", candidate.get_info().name);
            }
            candidate
        };

        let info = adapter.get_info();
        let backend_info = RendererBackendInfo {
            adapter_name: info.name.trim().to_ascii_lowercase(),
            backend: format!("{:?}", info.backend).to_ascii_lowercase(),
            device_type: format!("{:?}", info.device_type).to_ascii_lowercase(),
            is_hardware_gpu: !is_software_adapter(&info),
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("thrive-headless-wgpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .context("thrive-render: wgpu request_device failed")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thrive-stadium-wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SHADER.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thrive-frame-bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thrive-render-pl"),
            bind_group_layouts: &[Some(&uniform_bgl)],
            immediate_size: 0,
        });

        let solid_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 24,
                shader_location: 2,
            },
        ];
        let solid_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SolidVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &solid_attrs,
        };

        let solid_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("thrive-solid-pipe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_solid"),
                compilation_options: Default::default(),
                buffers: &[Some(solid_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_solid"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let line_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 12,
                shader_location: 1,
            },
        ];
        let line_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &line_attrs,
        };

        let line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("thrive-line-pipe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[Some(line_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thrive-frame-uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("thrive-frame-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let (color_tex, color_view, depth_view, readback_bufs, padded_bytes_per_row) =
            Self::create_targets(&device, width, height);

        let solid_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thrive-solid-vb"),
            size: (INITIAL_SOLID_VERT_CAP * std::mem::size_of::<SolidVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let solid_ibuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thrive-solid-ib"),
            size: (INITIAL_SOLID_IDX_CAP * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let line_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thrive-line-vb"),
            size: (INITIAL_LINE_VERT_CAP * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            backend_info,
            width,
            height,
            padded_bytes_per_row,
            color_tex,
            color_view,
            depth_view,
            readback_bufs,
            readback_in_flight: [None, None],
            readback_write_slot: 0,
            pipelined_readback: false,
            pipelined_primed: false,
            uniform_buf,
            uniform_bg,
            solid_pipe,
            line_pipe,
            solid_vbuf,
            solid_vbuf_cap: INITIAL_SOLID_VERT_CAP,
            solid_ibuf,
            solid_ibuf_cap: INITIAL_SOLID_IDX_CAP,
            line_vbuf,
            line_vbuf_cap: INITIAL_LINE_VERT_CAP,
            geometry: SceneGeometry::default(),
        })
    }

    fn create_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::TextureView,
        [wgpu::Buffer; 2],
        u32,
    ) {
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("thrive-offscreen-rgba8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("thrive-offscreen-depth32"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let padded_bytes = padded_row_bytes(width);
        let buf_size = padded_bytes as u64 * height as u64;
        let mk_staging = |slot: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if slot == 0 {
                    "thrive-staging-readback-0"
                } else {
                    "thrive-staging-readback-1"
                }),
                size: buf_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let readback_bufs = [mk_staging(0), mk_staging(1)];
        (color_tex, color_view, depth_view, readback_bufs, padded_bytes)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn backend_info(&self) -> &RendererBackendInfo {
        &self.backend_info
    }

    /// Enables or disables depth-1 pipelined double-buffered readback for live streaming.
    pub fn set_pipelined_readback(&mut self, enabled: bool) {
        if self.pipelined_readback != enabled {
            self.drain_all_pending_readbacks();
            self.pipelined_readback = enabled;
            self.pipelined_primed = false;
            self.readback_write_slot = 0;
        }
    }

    /// Resizes offscreen targets (clamped to `<= 1280×720`), recreating staging buffers only on size change.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (w, h) = clamp_dimensions(width, height);
        if w == self.width && h == self.height {
            return;
        }
        self.drain_all_pending_readbacks();
        let (color_tex, color_view, depth_view, readback_bufs, padded_bytes_per_row) =
            Self::create_targets(&self.device, w, h);
        self.width = w;
        self.height = h;
        self.padded_bytes_per_row = padded_bytes_per_row;
        self.color_tex = color_tex;
        self.color_view = color_view;
        self.depth_view = depth_view;
        self.readback_bufs = readback_bufs;
        self.pipelined_primed = false;
        self.readback_write_slot = 0;
    }

    fn ensure_geometry_buffers(&mut self) {
        if self.geometry.opaque_verts.len() > self.solid_vbuf_cap {
            self.solid_vbuf_cap = self.geometry.opaque_verts.len().next_power_of_two();
            self.solid_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("thrive-solid-vb"),
                size: (self.solid_vbuf_cap * std::mem::size_of::<SolidVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if self.geometry.opaque_indices.len() > self.solid_ibuf_cap {
            self.solid_ibuf_cap = self.geometry.opaque_indices.len().next_power_of_two();
            self.solid_ibuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("thrive-solid-ib"),
                size: (self.solid_ibuf_cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if self.geometry.line_verts.len() > self.line_vbuf_cap {
            self.line_vbuf_cap = self.geometry.line_verts.len().next_power_of_two();
            self.line_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("thrive-line-vb"),
                size: (self.line_vbuf_cap * std::mem::size_of::<LineVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
    }

    fn wait_pending_map(&self, pending: ReadbackPending) -> bool {
        let _ = self.device.poll(wgpu::PollType::Poll);
        if let Ok(res) = pending.rx.try_recv() {
            return res.is_ok();
        }
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(pending.sub_idx),
            timeout: None,
        });
        if let Ok(res) = pending.rx.try_recv() {
            return res.is_ok();
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        matches!(
            pending.rx.recv_timeout(std::time::Duration::from_secs(2)),
            Ok(Ok(()))
        )
    }

    fn drain_all_pending_readbacks(&mut self) {
        for slot in 0..2 {
            if let Some(pending) = self.readback_in_flight[slot].take()
                && self.wait_pending_map(pending)
            {
                self.readback_bufs[slot].unmap();
            }
        }
    }

    /// Renders `scene` into `dst_rgba` (resized in place to `width * height * 4` once,
    /// zero allocations on subsequent calls). Returns `true` when `dst_rgba` received a fresh frame.
    pub fn render_into(&mut self, scene: &RenderSceneSnapshot, dst_rgba: &mut Vec<u8>) -> bool {
        let byte_len = (self.width * self.height * 4) as usize;
        if dst_rgba.len() != byte_len {
            dst_rgba.resize(byte_len, 0);
        }

        self.geometry.build_from_snapshot(scene);
        self.ensure_geometry_buffers();

        let aspect = self.width as f32 / self.height as f32;
        let eye_r = sim_to_render_pos(scene.camera.eye);
        let target_r = sim_to_render_pos(scene.camera.target);
        let up_r = sim_to_render_dir(scene.camera.up).normalized_or(Vec3::Y);
        let view = Mat4::look_at_rh(eye_r, target_r, up_r);
        let proj = Mat4::perspective_rh_vk(
            scene.camera.fov_deg.clamp(25.0, 120.0).to_radians(),
            aspect,
            scene.camera.near.max(0.05),
            scene.camera.far.max(50.0),
        );
        let view_proj = proj * view;

        let key_dir = Vec3::new(0.42, 0.78, 0.46).normalized_or(Vec3::Y);
        let uniforms = FrameUniforms {
            view_proj: view_proj.cols,
            eye_pos: [eye_r.x, eye_r.y, eye_r.z, 1.0],
            key_dir: [key_dir.x, key_dir.y, key_dir.z, 0.0],
            mode: [
                if scene.monochrome_mode { 1.0 } else { 0.0 },
                if scene.dark_theme { 1.0 } else { 0.0 },
                0.0042,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if !self.geometry.opaque_verts.is_empty() {
            self.queue.write_buffer(
                &self.solid_vbuf,
                0,
                bytemuck::cast_slice(&self.geometry.opaque_verts),
            );
        }
        if !self.geometry.opaque_indices.is_empty() {
            self.queue.write_buffer(
                &self.solid_ibuf,
                0,
                bytemuck::cast_slice(&self.geometry.opaque_indices),
            );
        }
        if !self.geometry.line_verts.is_empty() {
            self.queue.write_buffer(
                &self.line_vbuf,
                0,
                bytemuck::cast_slice(&self.geometry.line_verts),
            );
        }

        // Pure zero-chroma OKLab backdrop clear (`r == g == b` in sRGB) when monochrome_mode = true.
        let clear_color = if scene.monochrome_mode {
            let v = if scene.dark_theme { 0.065 } else { 0.945 };
            wgpu::Color {
                r: v,
                g: v,
                b: v,
                a: 1.0,
            }
        } else if scene.dark_theme {
            wgpu::Color {
                r: 0.04,
                g: 0.07,
                b: 0.14,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.72,
                g: 0.80,
                b: 0.90,
                a: 1.0,
            }
        };

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("thrive-render-enc"),
            });

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("thrive-stadium-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if !self.geometry.opaque_indices.is_empty() {
                pass.set_pipeline(&self.solid_pipe);
                pass.set_bind_group(0, &self.uniform_bg, &[]);
                pass.set_vertex_buffer(0, self.solid_vbuf.slice(..));
                pass.set_index_buffer(self.solid_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..(self.geometry.opaque_indices.len() as u32), 0, 0..1);
            }

            if !self.geometry.line_verts.is_empty() {
                pass.set_pipeline(&self.line_pipe);
                pass.set_bind_group(0, &self.uniform_bg, &[]);
                pass.set_vertex_buffer(0, self.line_vbuf.slice(..));
                pass.draw(0..(self.geometry.line_verts.len() as u32), 0..1);
            }
        }

        let write_slot = if self.pipelined_readback {
            self.readback_write_slot
        } else {
            0
        };
        if let Some(stale) = self.readback_in_flight[write_slot].take()
            && self.wait_pending_map(stale)
        {
            self.readback_bufs[write_slot].unmap();
        }

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_bufs[write_slot],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        let sub_idx = self.queue.submit(std::iter::once(enc.finish()));

        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), wgpu::BufferAsyncError>>(1);
        self.readback_bufs[write_slot]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.readback_in_flight[write_slot] = Some(ReadbackPending { rx, sub_idx });

        let prev_slot = 1 - write_slot;
        let read_slot_opt = if !self.pipelined_readback {
            Some(write_slot)
        } else if !self.pipelined_primed {
            self.pipelined_primed = true;
            self.readback_write_slot = prev_slot;
            Some(write_slot)
        } else if self.readback_in_flight[prev_slot].is_some() {
            self.readback_write_slot = prev_slot;
            Some(prev_slot)
        } else {
            self.readback_write_slot = prev_slot;
            None
        };

        let mut wrote_frame = false;
        if let Some(read_slot) = read_slot_opt
            && let Some(pending) = self.readback_in_flight[read_slot].take()
            && self.wait_pending_map(pending)
        {
            let slice = self.readback_bufs[read_slot].slice(..);
            if let Ok(mapped) = slice.get_mapped_range() {
                let unpadded = (self.width * 4) as usize;
                let padded = self.padded_bytes_per_row as usize;
                if unpadded == padded {
                    dst_rgba.copy_from_slice(&mapped[..byte_len]);
                } else {
                    for y in 0..(self.height as usize) {
                        let src_off = y * padded;
                        let dst_off = y * unpadded;
                        dst_rgba[dst_off..dst_off + unpadded]
                            .copy_from_slice(&mapped[src_off..src_off + unpadded]);
                    }
                }
                wrote_frame = true;
            }
            self.readback_bufs[read_slot].unmap();
        }
        wrote_frame
    }

    /// Convenience zero-alloc ownership swap helper designed for `rune::Pixels::replace`.
    pub fn render_swap(
        &mut self,
        scene: &RenderSceneSnapshot,
        mut recycled: Vec<u8>,
    ) -> (bool, u32, u32, Vec<u8>) {
        let updated = self.render_into(scene, &mut recycled);
        (updated, self.width, self.height, recycled)
    }
}

impl Drop for HeadlessRenderer {
    fn drop(&mut self) {
        self.drain_all_pending_readbacks();
    }
}
