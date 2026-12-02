//! Jobs that read and write solutions from/to disk.

use crate::colors;
use crate::jobs::{Job, JobResult};
use crate::render;
use crate::resources::Configuration;
use crate::view_settings::ViewSettings;
use bevy::prelude::Vec3;
use dualcube::prelude::*;
use io::figure::{Annotation, CameraZoom, Figure, FigureParams, FigureStyle};
use std::path::{Path, PathBuf};

impl Job {
    /// Import a mesh or a solution; stops the running jobs.
    pub fn import(path: PathBuf, configuration: Configuration) -> Self {
        Self::new("importing", move || {
            info!("Importing solution from {}", path.display());
            match io::import_save(&path) {
                Ok(save) => Some(JobResult::Imported {
                    store: render::refresh(&save.solution, &configuration),
                    solution: save.solution,
                    skeleton: save.skeleton,
                    source: save
                        .source
                        .unwrap_or_else(|| std::fs::canonicalize(&path).unwrap_or(path.clone())),
                    name: path.file_stem().map(|s| s.to_string_lossy().into_owned()),
                }),
                Err(err) => {
                    warn!("Failed to import {}: {err:#}", path.display());
                    None
                }
            }
        })
        .preempting()
    }

    /// The figures of the solution (see `io::figure`) in a new folder `<name>_<timestamp>` of a directory, as
    /// `<name>_<figure>.<format>`, seen as `view`, next to `<name>.dc` (the solution and the skeleton stages).
    pub fn export_figures(
        solution: Solution,
        dir: PathBuf,
        name: String,
        view: ViewSettings,
        skeleton: Option<io::SkeletonSave>,
        source: Option<PathBuf>,
    ) -> Self {
        Self::new("exporting figures", move || {
            let name = if name.is_empty() {
                "model".to_owned()
            } else {
                name.clone()
            };
            let date = io::figure::today();
            let timestamp = io::figure::timestamp();
            let dir = dir.join(format!("{name}_{timestamp}"));
            if let Err(err) = std::fs::create_dir_all(&dir) {
                warn!("Failed to create {}: {err:#}", dir.display());
                return None;
            }
            info!("Exporting figures to {}", dir.display());
            figures(
                &solution,
                skeleton.as_ref(),
                &Figure::ALL,
                (&dir, &name),
                &name,
                &view,
                &date,
            );
            let save = dir.join(format!("{name}.dc"));
            match io::formats::dc::write(&solution, skeleton.as_ref(), source.as_deref(), &save) {
                Ok(()) => info!("Saved {}", save.display()),
                Err(err) => warn!("Failed to save {}: {err:#}", save.display()),
            }
            None
        })
    }

    /// The figure of the solution (see `io::figure`) seen as `view`, as `path` (with the extension of the figure
    /// format); with smoothed paths if it says so.
    pub fn export_figure(
        solution: Solution,
        skeleton: Option<io::SkeletonSave>,
        figure: Figure,
        path: PathBuf,
        name: String,
        view: ViewSettings,
    ) -> Self {
        Self::new("exporting figure", move || {
            let path = path.with_extension(view.format.extension());
            let Some(svg) = figure_as_seen(&solution, skeleton.as_ref(), figure, &name, &view)
            else {
                warn!("Nothing to export: no {} figure", figure.name());
                return None;
            };
            match io::figure::save_figure(&svg, &path) {
                Ok(()) => info!("Saved {}", path.display()),
                Err(err) => warn!("Failed to save {}: {err:#}", path.display()),
            }
            None
        })
    }

    /// A Dc save of the solution with the skeleton stages and the source of the model.
    pub fn save(
        solution: Solution,
        skeleton: Option<io::SkeletonSave>,
        source: Option<PathBuf>,
        path: PathBuf,
    ) -> Self {
        Self::new("saving", move || {
            if solution.mesh_ref.vert_ids().is_empty() {
                warn!("Nothing to save: the mesh is empty");
                return None;
            }
            if let Err(err) =
                io::formats::dc::write(&solution, skeleton.as_ref(), source.as_deref(), &path)
            {
                warn!("Failed to save {}: {err:#}", path.display());
            }
            None
        })
    }

    pub fn export(solution: Solution, path: PathBuf) -> Self {
        Self::new("exporting", move || {
            if solution.mesh_ref.vert_ids().is_empty() {
                warn!("Nothing to export: the mesh is empty");
                return None;
            }
            info!("Exporting solution to {}", path.display());
            if let Err(err) = io::export_solution(&solution, &path) {
                warn!("Failed to export {}: {err:#}", path.display());
            }
            None
        })
    }
}

// The SVG of a figure of the solution, seen in `view`, or `None` if it does not have it yet.
fn figure_as_seen(
    solution: &Solution,
    skeleton: Option<&io::SkeletonSave>,
    figure: Figure,
    name: &str,
    view: &ViewSettings,
) -> Option<String> {
    let date = io::figure::today();
    let (smoothed, params, style) = drawing(solution, name, view, &date);
    let solution = smoothed.as_ref().unwrap_or(solution);
    io::figure::figure_svg(solution, skeleton, figure, &params, &style)
}

// The figures it has of `which`, seen in `view`, as `<dir>/<stem>_<figure>.<format>`, labeled with `input`.
fn figures(
    solution: &Solution,
    skeleton: Option<&io::SkeletonSave>,
    which: &[Figure],
    (dir, stem): (&Path, &str),
    input: &str,
    view: &ViewSettings,
    date: &str,
) {
    let (smoothed, params, style) = drawing(solution, input, view, date);
    let solution = smoothed.as_ref().unwrap_or(solution);
    for &figure in which {
        let Some(svg) = io::figure::figure_svg(solution, skeleton, figure, &params, &style) else {
            continue;
        };
        let path = dir.join(format!(
            "{stem}_{}.{}",
            figure.slug(),
            view.format.extension()
        ));
        match io::figure::save_figure(&svg, &path) {
            Ok(()) => info!("Saved {}", path.display()),
            Err(err) => warn!("Failed to save {}: {err:#}", path.display()),
        }
    }
}

// What the figures of the solution are drawn with, seen in `view` and labeled with `input`: the solution with smoothed
// paths (if the view says so), the parameters and the style.
fn drawing(
    solution: &Solution,
    input: &str,
    view: &ViewSettings,
    date: &str,
) -> (Option<Solution>, FigureParams, FigureStyle) {
    let smoothed = if view.smooth_paths {
        render::smoothed(solution)
    } else {
        None
    };
    let (direction, up) = view.figure_camera();
    // The camera's eye, from the main view into the coordinates of the mesh.
    let zoom = view.zoom.then(|| {
        let (scale, translation) = solution.mesh_ref.scale_translation();
        let eye = view.eye - Vec3::from(render::Objects::InputMesh);
        CameraZoom {
            eye: render::gizmos::view_to_world(eye, translation, scale),
            fov: f64::from(view.fov),
            aspect: f64::from(view.aspect),
        }
    });
    let params = FigureParams {
        view: direction,
        up,
        loop_width: view.loop_width,
        // As on the model (see `render::objects::input_mesh::path_bands`).
        path_width: 0.6 * view.loop_width,
        annotation: view.label.then(|| Annotation {
            input: input.to_owned(),
            score: smoothed.as_ref().unwrap_or(solution).get_quality(),
            date: date.to_owned(),
        }),
        zoom,
        ..FigureParams::default()
    };
    let axes = DIRECTIONS;
    let style = FigureStyle {
        primal: axes.map(|d| colors::from_direction(d, Some(Perspective::Primal), None)),
        light_mix: render::LIGHT_MIX,
        dual: axes.map(|d| colors::from_direction(d, Some(Perspective::Dual), None)),
        ..FigureStyle::default()
    };
    (smoothed, params, style)
}

#[cfg(test)]
mod tests;
