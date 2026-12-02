use super::*;
use crate::resources::FigureFormat;
use bevy::prelude::Vec3;
use std::sync::mpsc;

#[test]
fn exported_figures_come_with_a_save_that_restores_them() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = root.join("crates/mehsh/assets/tetrahedron.obj");
    let solution = io::import_solution(&model).unwrap();
    let dir = root.join("target/ui-smoke/export_figures");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let view = ViewSettings {
        eye: Vec3::new(3., 2., 1.5),
        target: Vec3::new(0.25, 0., 0.),
        up: Vec3::Z,
        loop_width: 0.01,
        format: FigureFormat::Svg,
        label: true,
        smooth_paths: false,
        zoom: false,
        fov: 0.75,
        aspect: 1.,
    };
    let skeleton = io::SkeletonSave {
        failure: Some((
            dualcube::skeleton::pipeline::Stage::Labeling,
            "message".to_owned(),
        )),
        ..Default::default()
    };
    let job = Job::export_figures(
        solution,
        dir.clone(),
        "tet".to_owned(),
        view,
        Some(skeleton),
        Some(model.clone()),
    );
    let (sender, _) = mpsc::channel();
    assert!((job.run)(&sender).is_none());

    // Everything goes in one new folder, `tet_<timestamp>`.
    let folders = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    let [dir] = &folders[..] else {
        panic!("expected one folder, found {folders:?}");
    };
    let folder = dir.file_name().unwrap().to_string_lossy();
    assert!(folder.starts_with("tet_20") && folder.len() == "tet_YYYY-MM-DD_HHMMSS".len());
    assert!(dir.join("tet_mesh.svg").exists());
    let import = Job::import(dir.join("tet.dc"), Configuration::default());
    let Some(JobResult::Imported {
        skeleton, source, ..
    }) = (import.run)(&sender)
    else {
        panic!("the save does not import");
    };
    assert_eq!(source, model);
    let failure = skeleton.and_then(|s| s.failure).map(|(_, message)| message);
    assert_eq!(failure.as_deref(), Some("message"));
}

#[test]
fn an_exported_view_is_one_figure_in_the_chosen_format() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let solution = io::import_solution(&root.join("crates/mehsh/assets/tetrahedron.obj")).unwrap();
    let dir = root.join("target/ui-smoke/export_figure");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let view = ViewSettings {
        eye: Vec3::new(3., 2., 1.5),
        target: Vec3::ZERO,
        up: Vec3::Z,
        loop_width: 0.01,
        format: FigureFormat::Png,
        label: true,
        smooth_paths: false,
        zoom: false,
        fov: 0.75,
        aspect: 1.,
    };
    // The extension follows the format.
    let job = Job::export_figure(
        solution,
        None,
        Figure::InputMesh,
        dir.join("tet_mesh.svg"),
        "tet".to_owned(),
        view,
    );
    let (sender, _) = mpsc::channel();
    assert!((job.run)(&sender).is_none());
    let files = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(files, ["tet_mesh.png"]);
}
