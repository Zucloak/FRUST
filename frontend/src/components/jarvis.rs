//! Pure Rust 3D orbital animation engine for Autopilot Mode background.
//! Renders a JARVIS-style holographic core using web_sys CanvasRenderingContext2d.
//! Zero JavaScript dependency.

use leptos::prelude::*;
use std::cell::RefCell;
use std::f64::consts::PI;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

// ─── 3D Math ────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct Point3D {
    x: f64,
    y: f64,
    z: f64,
}

const FOCAL_LENGTH: f64 = 1000.0;
const CAMERA_Z: f64 = 300.0;

struct Projected {
    x: f64,
    y: f64,
    scale: f64,
    z: f64,
}

fn project(p: &Point3D, cx: f64, cy: f64) -> Projected {
    let scale = FOCAL_LENGTH / (FOCAL_LENGTH + p.z + CAMERA_Z);
    Projected {
        x: p.x * scale + cx,
        y: p.y * scale + cy,
        scale,
        z: p.z,
    }
}

fn rotate_x(p: &mut Point3D, angle: f64) {
    let (cos, sin) = (angle.cos(), angle.sin());
    let y = p.y * cos - p.z * sin;
    let z = p.y * sin + p.z * cos;
    p.y = y;
    p.z = z;
}

fn rotate_y(p: &mut Point3D, angle: f64) {
    let (cos, sin) = (angle.cos(), angle.sin());
    let x = p.x * cos + p.z * sin;
    let z = -p.x * sin + p.z * cos;
    p.x = x;
    p.z = z;
}

fn rotate_z(p: &mut Point3D, angle: f64) {
    let (cos, sin) = (angle.cos(), angle.sin());
    let x = p.x * cos - p.y * sin;
    let y = p.x * sin + p.y * cos;
    p.x = x;
    p.y = y;
}

// ─── Entity Definitions ─────────────────────────────────────────────────────────

struct LightArc {
    radius: f64,
    length: f64,
    base_width: f64,
    color: String,
    tilt_x: f64,
    tilt_y: f64,
    speed_z: f64,
    current_angle: f64,
    wobble_x: f64,
    wobble_y: f64,
}

struct FragmentedSegment {
    start: f64,
    end: f64,
}

struct FragmentedTrack {
    radius: f64,
    width: f64,
    color: String,
    base_alpha: f64,
    tilt_x: f64,
    tilt_y: f64,
    speed_z: f64,
    segments: Vec<FragmentedSegment>,
    wobble_x: f64,
    wobble_y: f64,
}

struct ComplexTrack {
    track_type: String, // "comb", "ladder", "strip"
    radius: f64,
    depth: f64,
    tick_count: usize,
    tick_variations: Vec<f64>,
    color: String,
    tilt_x: f64,
    tilt_y: f64,
    speed_z: f64,
    wobble_x: f64,
    wobble_y: f64,
}

struct Gauge {
    radius: f64,
    tick_length: f64,
    color: String,
    tilt_x: f64,
    tilt_y: f64,
    speed_z: f64,
    ticks: Vec<f64>,
}

struct DataNode {
    parent_idx: usize, // index into fragmented_tracks
    offset_angle: f64,
    text: String,
}

// ─── Scene State ─────────────────────────────────────────────────────────────────

struct JarvisScene {
    arcs: Vec<LightArc>,
    fragmented_tracks: Vec<FragmentedTrack>,
    complex_tracks: Vec<ComplexTrack>,
    gauges: Vec<Gauge>,
    data_nodes: Vec<DataNode>,
    time: f64,
    // Model color (R, G, B)
    core_color: (u8, u8, u8),
    // Speed multiplier (1.0 normal, 3.0 when thinking)
    speed_mult: f64,
}

fn pseudo_random(seed: u32) -> f64 {
    let x = ((seed.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) & 0x7fff;
    x as f64 / 32768.0
}

impl JarvisScene {
    fn new(core_color: (u8, u8, u8)) -> Self {
        let mut scene = JarvisScene {
            arcs: Vec::new(),
            fragmented_tracks: Vec::new(),
            complex_tracks: Vec::new(),
            gauges: Vec::new(),
            data_nodes: Vec::new(),
            time: 0.0,
            core_color,
            speed_mult: 1.0,
        };
        scene.build_hierarchy();
        scene
    }

    fn build_hierarchy(&mut self) {
        let mut seed: u32 = 42;
        let mut rng = |s: &mut u32| -> f64 {
            *s = s.wrapping_mul(1103515245).wrapping_add(12345);
            ((*s >> 16) & 0x7fff) as f64 / 32768.0
        };

        let (cr, cg, cb) = self.core_color;

        // TIER 0: Micro-Mechanical Gyro
        self.arcs.push(LightArc {
            radius: 20.0, length: PI * 2.0, base_width: 1.0,
            color: format!("{}, {}, {}", cr, cg.max(90), cb), tilt_x: 0.0, tilt_y: 0.0, speed_z: 0.05,
            current_angle: rng(&mut seed) * PI * 2.0,
            wobble_x: (rng(&mut seed) - 0.5) * 0.005, wobble_y: (rng(&mut seed) - 0.5) * 0.005,
        });
        self.arcs.push(LightArc {
            radius: 25.0, length: PI * 2.0, base_width: 0.8,
            color: format!("{}, {}, {}", cr, cg.max(70), cb), tilt_x: PI / 2.0, tilt_y: 0.0, speed_z: 0.04,
            current_angle: rng(&mut seed) * PI * 2.0,
            wobble_x: (rng(&mut seed) - 0.5) * 0.005, wobble_y: (rng(&mut seed) - 0.5) * 0.005,
        });
        self.arcs.push(LightArc {
            radius: 30.0, length: PI * 2.0, base_width: 0.8,
            color: format!("{}, {}, {}", cr, cg.max(50), cb), tilt_x: 0.0, tilt_y: PI / 2.0, speed_z: 0.03,
            current_angle: rng(&mut seed) * PI * 2.0,
            wobble_x: (rng(&mut seed) - 0.5) * 0.005, wobble_y: (rng(&mut seed) - 0.5) * 0.005,
        });

        // TIER 1: Inner Frantic Rings
        for _ in 0..15 {
            self.arcs.push(LightArc {
                radius: 50.0 + rng(&mut seed) * 30.0,
                length: 0.5,
                base_width: 0.5 + rng(&mut seed) * 1.0,
                color: format!("{}, {}, {}", cr, cg.max(80), cb),
                tilt_x: rng(&mut seed) * PI,
                tilt_y: rng(&mut seed) * PI,
                speed_z: (rng(&mut seed) - 0.5) * 0.15,
                current_angle: rng(&mut seed) * PI * 2.0,
                wobble_x: (rng(&mut seed) - 0.5) * 0.005,
                wobble_y: (rng(&mut seed) - 0.5) * 0.005,
            });
        }

        // TIER 2: Shattered Volume (fragmented tracks)
        for _ in 0..50 {
            let seg_count = 2 + (rng(&mut seed) * 5.0) as usize;
            let gap_size = 0.2 + rng(&mut seed) * 0.5;
            let mut segments = Vec::new();
            let mut current_angle = 0.0;
            for _ in 0..seg_count {
                let seg_len = (PI * 2.0 / seg_count as f64) * (1.0 - gap_size) * (0.5 + rng(&mut seed));
                segments.push(FragmentedSegment { start: current_angle, end: current_angle + seg_len });
                current_angle += seg_len + (PI * 2.0 / seg_count as f64) * gap_size;
                if current_angle > PI * 2.0 { break; }
            }
            let sec_g = 30 + (rng(&mut seed) * 50.0) as u8;
            self.fragmented_tracks.push(FragmentedTrack {
                radius: 90.0 + rng(&mut seed) * 150.0,
                width: 0.3 + rng(&mut seed) * 0.8,
                color: format!("{}, {}, {}", cr, sec_g.max(cg / 2), cb),
                base_alpha: 0.3 + rng(&mut seed) * 0.5,
                tilt_x: rng(&mut seed) * PI,
                tilt_y: rng(&mut seed) * PI,
                speed_z: (rng(&mut seed) - 0.5) * 0.03,
                segments,
                wobble_x: (rng(&mut seed) - 0.5) * 0.008,
                wobble_y: (rng(&mut seed) - 0.5) * 0.008,
            });
        }

        // TIER 3: Heavy Smooth C-Sweeps
        for _ in 0..12 {
            self.arcs.push(LightArc {
                radius: 140.0 + rng(&mut seed) * 100.0,
                length: 1.5,
                base_width: 1.0 + rng(&mut seed) * 1.5,
                color: format!("{}, {}, {}", cr, cg.max(70), cb),
                tilt_x: rng(&mut seed) * PI,
                tilt_y: rng(&mut seed) * PI,
                speed_z: (rng(&mut seed) - 0.5) * 0.02,
                current_angle: rng(&mut seed) * PI * 2.0,
                wobble_x: (rng(&mut seed) - 0.5) * 0.005,
                wobble_y: (rng(&mut seed) - 0.5) * 0.005,
            });
        }

        // TIER 4: Mechanical Infrastructure
        let mech_configs = [
            ("comb", 130.0, 20.0, 120usize, 0.5, 1.2, 0.008),
            ("comb", 190.0, 30.0, 180, -0.4, 0.8, -0.005),
            ("ladder", 240.0, 15.0, 60, 1.2, -0.5, 0.004),
            ("ladder", 240.0, 25.0, 60, 0.2, 0.6, -0.002),
            ("strip", 260.0, 5.0, 240, 0.3, 0.3, -0.001),
        ];
        for (tt, radius, depth, tc, tx, ty, sz) in &mech_configs {
            let mut tick_vars = Vec::new();
            for _ in 0..*tc {
                tick_vars.push(0.3 + rng(&mut seed) * 0.7);
            }
            self.complex_tracks.push(ComplexTrack {
                track_type: tt.to_string(),
                radius: *radius, depth: *depth, tick_count: *tc,
                tick_variations: tick_vars,
                color: format!("{}, {}, {}", cr, cg.max(60), cb),
                tilt_x: *tx, tilt_y: *ty, speed_z: *sz,
                wobble_x: (rng(&mut seed) - 0.5) * 0.002,
                wobble_y: (rng(&mut seed) - 0.5) * 0.002,
            });
        }

        // Gauge
        let mut ticks = Vec::new();
        for i in 0..180 {
            if rng(&mut seed) > 0.8 { continue; }
            ticks.push((PI * 2.0 / 180.0) * i as f64);
        }
        self.gauges.push(Gauge {
            radius: 270.0, tick_length: 10.0,
            color: format!("{}, {}, {}", cr.min(220), cg.max(40), cb),
            tilt_x: 0.1, tilt_y: 0.3, speed_z: 0.003, ticks,
        });

        // Dense perimeter framing
        for _ in 0..15 {
            let seg_count = 2 + (rng(&mut seed) * 2.0) as usize;
            let mut segments = Vec::new();
            let mut current_angle = 0.0;
            for _ in 0..seg_count {
                let seg_len = (PI * 2.0 / seg_count as f64) * 0.9 * (0.5 + rng(&mut seed));
                segments.push(FragmentedSegment { start: current_angle, end: current_angle + seg_len });
                current_angle += seg_len + (PI * 2.0 / seg_count as f64) * 0.1;
                if current_angle > PI * 2.0 { break; }
            }
            let sec_g = 60 + (rng(&mut seed) * 40.0) as u8;
            self.fragmented_tracks.push(FragmentedTrack {
                radius: 270.0 + rng(&mut seed) * 15.0,
                width: 0.5 + rng(&mut seed) * 0.8,
                color: format!("{}, {}, {}", cr, sec_g.max(cg / 2), cb),
                base_alpha: 0.5 + rng(&mut seed) * 0.3,
                tilt_x: rng(&mut seed) * PI,
                tilt_y: rng(&mut seed) * PI,
                speed_z: (rng(&mut seed) - 0.5) * 0.04,
                segments,
                wobble_x: (rng(&mut seed) - 0.5) * 0.008,
                wobble_y: (rng(&mut seed) - 0.5) * 0.008,
            });
        }

        // Data nodes
        let ft_len = self.fragmented_tracks.len();
        for i in 0..5 {
            let parent_idx = ((seed as usize).wrapping_add(i * 7)) % ft_len;
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            self.data_nodes.push(DataNode {
                parent_idx,
                offset_angle: rng(&mut seed) * PI * 2.0,
                text: format!("FRAG.{:02}//ARC.1", (rng(&mut seed) * 99.0) as u32),
            });
        }
    }

    fn render(&mut self, ctx: &web_sys::CanvasRenderingContext2d, w: f64, h: f64) {
        let cx = w / 2.0;
        let cy = h / 2.0;
        let sm = self.speed_mult;

        ctx.clear_rect(0.0, 0.0, w, h);
        ctx.set_global_composite_operation("lighter").ok();
        self.time += 1.0 * sm;
        let t = self.time;

        // 1. Gauges
        for gauge in &self.gauges {
            ctx.set_line_width(0.5);
            for &angle in &gauge.ticks {
                let spun = angle + t * gauge.speed_z;
                let mut p1 = Point3D { x: spun.cos() * gauge.radius, y: 0.0, z: spun.sin() * gauge.radius };
                let mut p2 = Point3D { x: spun.cos() * (gauge.radius - gauge.tick_length), y: 0.0, z: spun.sin() * (gauge.radius - gauge.tick_length) };
                for p in [&mut p1, &mut p2] {
                    rotate_z(p, gauge.tilt_x); rotate_x(p, gauge.tilt_y);
                    rotate_x(p, t * 0.002); rotate_y(p, t * 0.002);
                }
                let pr1 = project(&p1, cx, cy);
                let pr2 = project(&p2, cx, cy);
                let da = (1.0 - pr1.z.abs() / 600.0).max(0.01);
                ctx.set_stroke_style_str(&format!("rgba({}, {})", gauge.color, da * 0.5));
                ctx.begin_path();
                ctx.move_to(pr1.x, pr1.y);
                ctx.line_to(pr2.x, pr2.y);
                ctx.stroke();
            }
        }

        // 2. Complex tracks
        for track in &self.complex_tracks {
            let local_spin = t * track.speed_z;
            let tumble_x = t * track.wobble_x;
            let tumble_y = t * track.wobble_y;
            for i in 0..track.tick_count {
                let angle = (PI * 2.0 / track.tick_count as f64) * i as f64 + local_spin;
                let h_mult = if track.track_type == "comb" { track.tick_variations[i] } else { 1.0 };
                let cd = track.depth * h_mult;
                let mut p_in = Point3D { x: angle.cos() * track.radius, y: 0.0, z: angle.sin() * track.radius };
                let mut p_out = Point3D { x: angle.cos() * (track.radius + cd), y: 0.0, z: angle.sin() * (track.radius + cd) };
                let next_angle = (PI * 2.0 / track.tick_count as f64) * (i + 1) as f64 + local_spin;
                let mut p_next_in = Point3D { x: next_angle.cos() * track.radius, y: 0.0, z: next_angle.sin() * track.radius };
                let mut p_next_out = Point3D { x: next_angle.cos() * (track.radius + cd), y: 0.0, z: next_angle.sin() * (track.radius + cd) };
                for p in [&mut p_in, &mut p_out, &mut p_next_in, &mut p_next_out] {
                    rotate_z(p, track.tilt_x); rotate_x(p, track.tilt_y);
                    rotate_x(p, tumble_x); rotate_y(p, tumble_y);
                }
                let pr_in = project(&p_in, cx, cy);
                let pr_out = project(&p_out, cx, cy);
                let pr_next_in = project(&p_next_in, cx, cy);
                let pr_next_out = project(&p_next_out, cx, cy);
                let fd = pr_in.z.abs();
                let da = (1.0 - fd / 600.0).max(0.01);
                ctx.set_stroke_style_str(&format!("rgba({}, {})", track.color, da * 0.5));
                ctx.set_line_width(0.5 + fd * 0.002);
                ctx.begin_path();
                ctx.move_to(pr_in.x, pr_in.y); ctx.line_to(pr_out.x, pr_out.y);
                ctx.move_to(pr_in.x, pr_in.y); ctx.line_to(pr_next_in.x, pr_next_in.y);
                if track.track_type == "ladder" || track.track_type == "strip" {
                    ctx.move_to(pr_out.x, pr_out.y); ctx.line_to(pr_next_out.x, pr_next_out.y);
                }
                ctx.stroke();
                // Terminal nodes on comb tracks
                if track.track_type == "comb" && pr_out.scale > 0.0 {
                    ctx.begin_path();
                    let nr = 2.0 * pr_out.scale;
                    let _ = ctx.arc(pr_out.x, pr_out.y, nr, 0.0, PI * 2.0);
                    if i % 3 == 0 {
                        ctx.set_fill_style_str(&format!("rgba({}, {})", track.color, da * 0.8));
                        ctx.fill();
                    } else {
                        ctx.set_line_width(0.8 * pr_out.scale);
                        ctx.stroke();
                    }
                }
            }
        }

        // 3. Fragmented rings
        for track in &self.fragmented_tracks {
            let tumble_x = t * track.wobble_x;
            let tumble_y = t * track.wobble_y;
            let local_spin = t * track.speed_z;
            for seg in &track.segments {
                ctx.begin_path();
                let mut avg_z = 0.0;
                let mut count = 0u32;
                let mut angle = seg.start;
                let mut first = true;
                while angle <= seg.end {
                    let spun = angle + local_spin;
                    let mut p = Point3D { x: spun.cos() * track.radius, y: 0.0, z: spun.sin() * track.radius };
                    rotate_z(&mut p, track.tilt_x); rotate_x(&mut p, track.tilt_y);
                    rotate_x(&mut p, tumble_x); rotate_y(&mut p, tumble_y);
                    let pr = project(&p, cx, cy);
                    avg_z += pr.z;
                    count += 1;
                    if first { ctx.move_to(pr.x, pr.y); first = false; }
                    else { ctx.line_to(pr.x, pr.y); }
                    angle += 0.08;
                }
                if count > 0 {
                    avg_z /= count as f64;
                    let fd = avg_z.abs();
                    let da = (1.0 - fd / 600.0).max(0.01);
                    ctx.set_line_width(track.width + fd * 0.002);
                    ctx.set_stroke_style_str(&format!("rgba({}, {})", track.color, track.base_alpha * da));
                    ctx.stroke();
                }
            }
        }

        // 4. Light arcs
        for arc in &mut self.arcs {
            arc.current_angle += arc.speed_z * sm;
            let head = arc.current_angle;
            let tail = arc.current_angle - arc.length;
            ctx.set_line_cap("butt");
            ctx.begin_path();
            let mut avg_z = 0.0;
            let mut count = 0u32;
            let mut angle = tail;
            let mut first = true;
            while angle <= head {
                let mut p = Point3D { x: angle.cos() * arc.radius, y: 0.0, z: angle.sin() * arc.radius };
                rotate_z(&mut p, arc.tilt_x); rotate_x(&mut p, arc.tilt_y);
                rotate_x(&mut p, t * arc.wobble_x); rotate_y(&mut p, t * arc.wobble_y);
                let pr = project(&p, cx, cy);
                avg_z += pr.z;
                count += 1;
                if first { ctx.move_to(pr.x, pr.y); first = false; }
                else { ctx.line_to(pr.x, pr.y); }
                angle += 0.05;
            }
            if count > 0 {
                avg_z /= count as f64;
                let fd = avg_z.abs();
                let da = (1.0 - fd / 600.0).max(0.01);
                ctx.set_line_width(arc.base_width + fd * 0.002);
                ctx.set_stroke_style_str(&format!("rgba({}, {})", arc.color, da * 0.8));
                ctx.stroke();
            }
        }

        // 5. Data nodes
        ctx.set_text_align("left");
        ctx.set_text_baseline("middle");
        for node in &self.data_nodes {
            if node.parent_idx >= self.fragmented_tracks.len() { continue; }
            let frag = &self.fragmented_tracks[node.parent_idx];
            if frag.segments.is_empty() { continue; }
            let seg = &frag.segments[0];
            let spun = seg.start + node.offset_angle + t * frag.speed_z;
            let mut p = Point3D { x: spun.cos() * frag.radius, y: 0.0, z: spun.sin() * frag.radius };
            rotate_z(&mut p, frag.tilt_x); rotate_x(&mut p, frag.tilt_y);
            rotate_x(&mut p, t * frag.wobble_x); rotate_y(&mut p, t * frag.wobble_y);
            let pr = project(&p, cx, cy);
            if pr.scale > 0.0 && pr.z > -100.0 {
                let da = (1.0 - pr.z.abs() / 300.0).max(0.0);
                let fs = (14.0 * pr.scale).max(8.0);
                let _ = ctx.set_font(&format!("{:.0}px 'Courier New', monospace", fs));
                let (cr, cg, cb) = self.core_color;
                ctx.set_line_width(0.5);
                ctx.set_stroke_style_str(&format!("rgba({}, {}, {}, {})", cr, (cg as f64 * 0.7) as u8, cb, da * 0.5));
                ctx.begin_path();
                ctx.move_to(pr.x, pr.y);
                ctx.line_to(pr.x + 15.0 * pr.scale, pr.y - 15.0 * pr.scale);
                ctx.stroke();
                ctx.set_fill_style_str(&format!("rgba({}, {}, {}, {})", cr, cg, cb, da * 0.9));
                let _ = ctx.fill_text(&node.text, pr.x + 18.0 * pr.scale, pr.y - 15.0 * pr.scale);
            }
        }
    }
}

// ─── Model Color Resolution ──────────────────────────────────────────────────────

fn model_to_color(model_id: &str) -> (u8, u8, u8) {
    let lower = model_id.to_lowercase();
    if lower.contains("qwen") {
        (160, 80, 255) // Purple for Qwen
    } else if lower.contains("gemma") || lower.contains("funcgemma") {
        (120, 255, 160) // White-green for Gemma family
    } else {
        (255, 90, 0) // Default orange
    }
}

// ─── Leptos Component ────────────────────────────────────────────────────────────

#[component]
pub fn JarvisCanvas(
    model_id: RwSignal<String>,
    is_generating: RwSignal<bool>,
    is_thinking: RwSignal<bool>,
) -> impl IntoView {
    let canvas_ref = NodeRef::<leptos::html::Canvas>::new();

    // Shared scene state
    let scene: Rc<RefCell<Option<JarvisScene>>> = Rc::new(RefCell::new(None));
    let anim_handle: Rc<RefCell<Option<i32>>> = Rc::new(RefCell::new(None));

    // Build / rebuild scene when model_id changes
    let scene_clone = scene.clone();
    Effect::new(move |_| {
        let mid = model_id.get();
        let color = model_to_color(&mid);
        *scene_clone.borrow_mut() = Some(JarvisScene::new(color));
    });

    // Update speed based on thinking state
    let scene_speed = scene.clone();
    Effect::new(move |_| {
        let thinking = is_thinking.get();
        let generating = is_generating.get();
        if let Some(ref mut s) = *scene_speed.borrow_mut() {
            s.speed_mult = if generating && thinking { 3.0 } else if generating { 1.5 } else { 1.0 };
        }
    });

    // Start render loop after mount
    let scene_render = scene.clone();
    let anim_clone = anim_handle.clone();

    Effect::new(move |_| {
        let canvas_el = canvas_ref.get();
        if canvas_el.is_none() { return; }
        let leptos_el = canvas_el.unwrap();
        // Cast from Leptos element to web_sys::HtmlCanvasElement
        let canvas: web_sys::HtmlCanvasElement = leptos_el.clone().dyn_into().unwrap();

        // Set canvas size from parent
        if let Some(parent_el) = canvas.parent_element() {
            let rect = parent_el.get_bounding_client_rect();
            let dpr = web_sys::window().map(|w| w.device_pixel_ratio()).unwrap_or(1.0);
            let w = rect.width();
            let h = rect.height();
            canvas.set_width((w * dpr) as u32);
            canvas.set_height((h * dpr) as u32);
            let _ = canvas.set_attribute("style", &format!("display:block;width:{}px;height:{}px;", w, h));

            if let Ok(Some(ctx_val)) = canvas.get_context("2d") {
                let ctx: web_sys::CanvasRenderingContext2d = ctx_val.unchecked_into();
                let _ = ctx.scale(dpr, dpr);

                let scene_ref = scene_render.clone();
                let anim_ref = anim_clone.clone();

                // Animation frame loop using a recursive closure pattern
                let f: Rc<RefCell<Option<Closure<dyn FnMut()>>>> = Rc::new(RefCell::new(None));
                let g = f.clone();

                let canvas_w = w;
                let canvas_h = h;

                *g.borrow_mut() = Some(Closure::wrap(Box::new(move || {
                    if let Some(ref mut s) = *scene_ref.borrow_mut() {
                        s.render(&ctx, canvas_w, canvas_h);
                    }
                    if let Some(window) = web_sys::window() {
                        let handle = window.request_animation_frame(
                            f.borrow().as_ref().unwrap().as_ref().unchecked_ref()
                        ).unwrap_or(0);
                        *anim_ref.borrow_mut() = Some(handle);
                    }
                }) as Box<dyn FnMut()>));

                // Kick off the first frame
                if let Some(window) = web_sys::window() {
                    let handle = window.request_animation_frame(
                        g.borrow().as_ref().unwrap().as_ref().unchecked_ref()
                    ).unwrap_or(0);
                    *anim_clone.borrow_mut() = Some(handle);
                }
            }
        }
    });

    // Note: cleanup happens naturally when the canvas is removed from DOM.
    // The requestAnimationFrame callback will stop since the context is gone.

    view! {
        <div style="position:absolute;inset:0;z-index:0;pointer-events:none;overflow:hidden;opacity:0.5;mix-blend-mode:screen;">
            <canvas node_ref=canvas_ref style="display:block;width:100%;height:100%;"></canvas>
        </div>
    }
}
