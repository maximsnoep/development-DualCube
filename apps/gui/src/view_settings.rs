//! The camera and the figure settings that exported figures are made with.

use crate::resources::{Configuration, FigureFormat};
use bevy::prelude::*;
use bevy_orbit_camera::LookTransform;
use dualcube::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewSettings {
    pub eye: Vec3,
    pub target: Vec3,
    /// The camera's up; its part orthogonal to the view is up on the page.
    pub up: Vec3,
    pub loop_width: f64,
    pub format: FigureFormat,
    pub label: bool,
    pub smooth_paths: bool,
    /// Frame the figures on the model as the camera does (its eye, field of view and window), instead of fitting the
    /// model.
    pub zoom: bool,
    /// The camera's vertical field of view (radians) and the width over the height of its window.
    pub fov: f32,
    pub aspect: f32,
}

impl ViewSettings {
    pub fn current(look: &LookTransform, projection: &Projection, conf: &Configuration) -> Self {
        let perspective = match projection {
            Projection::Perspective(perspective) => perspective.clone(),
            _ => PerspectiveProjection::default(),
        };
        Self {
            eye: look.eye,
            target: look.target,
            up: look.up,
            loop_width: conf.loop_width,
            format: conf.figure_format,
            label: conf.figure_label,
            smooth_paths: conf.smooth_paths,
            zoom: conf.figure_zoom,
            fov: perspective.fov,
            aspect: perspective.aspect_ratio,
        }
    }

    /// The direction the figures look in, and up on their page.
    pub fn figure_camera(&self) -> (Vector3D, Vector3D) {
        let forward = (self.target - self.eye).normalize_or(Vec3::NEG_Z);
        (vector(forward), vector(self.up))
    }
}

fn vector(v: Vec3) -> Vector3D {
    Vector3D::new(f64::from(v.x), f64::from(v.y), f64::from(v.z))
}
