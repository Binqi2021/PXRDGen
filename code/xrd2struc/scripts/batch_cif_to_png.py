#!/usr/bin/env python
"""
Batch convert CIF files to PNG images using OVITO and pymatgen.

Usage:
    python batch_cif_to_png.py --input_dir <cif_dir> --output_dir <png_dir>
"""

import argparse
from pathlib import Path
from typing import Optional

import warnings
warnings.filterwarnings('ignore', message='.*OVITO.*PyPI')

try:
    from ovito.io import import_file
    from ovito.vis import Viewport, TachyonRenderer
    import ovito
    OVITO_AVAILABLE = True
except ImportError:
    OVITO_AVAILABLE = False
    print("Warning: OVITO not installed. Install with: pip install ovito")

from pymatgen.core import Structure


def render_cif_with_ovito(cif_path: Path, output_path: Path) -> bool:
    """Render a CIF file to PNG using OVITO in ball-and-stick style."""
    if not OVITO_AVAILABLE:
        raise ImportError("OVITO is not installed")

    try:
        from ovito.modifiers import CreateBondsModifier
        from ovito.vis import ParticlesVis, SimulationCellVis

        # Clear previous scene
        ovito.scene.pipelines.clear()

        # Import CIF
        pipeline = import_file(str(cif_path))

        # Create bonds using VdW-radius-based cutoffs (scales per element type)
        bonds_mod = CreateBondsModifier(mode=CreateBondsModifier.Mode.VdWRadius)
        bonds_mod.vis.width = 0.3        # thin bond cylinders
        bonds_mod.vis.flat_shading = False   # cylindrical bonds
        bonds_mod.vis.coloring_mode = bonds_mod.vis.ColoringMode.ByParticle  # each half colored by its atom
        pipeline.modifiers.append(bonds_mod)

        pipeline.add_to_scene()
        data = pipeline.compute()

        # --- Particle display: small spheres (ball-and-stick, not space-filling) ---
        particles_vis = data.particles.vis
        particles_vis.radius = 0.35      # uniform reduced radius
        particles_vis.shape = ParticlesVis.Shape.Sphere

        # --- Unit cell wireframe: keep visible, dark line on white bg ---
        cell_vis = data.cell.vis
        cell_vis.render_cell = True
        cell_vis.line_width = 0.08
        cell_vis.rendering_color = (0.15, 0.15, 0.15)

        # Orthographic viewport with fixed camera direction
        viewport = Viewport()
        viewport.type = Viewport.Type.Ortho
        viewport.camera_dir = (2, 1, -1)
        viewport.zoom_all()

        # Render — no shadows/AO for clean publication style
        renderer = TachyonRenderer(shadows=False, ambient_occlusion=False)
        viewport.render_image(
            filename=str(output_path),
            size=(1200, 1200),
            renderer=renderer,
            background=(1.0, 1.0, 1.0),
        )

        return True
    except Exception as e:
        print(f"Error rendering {cif_path.name}: {e}")
        return False


def validate_cif_with_pymatgen(cif_path: Path) -> Optional[Structure]:
    """
    Validate CIF file using pymatgen and return Structure object.

    Args:
        cif_path: Path to CIF file

    Returns:
        Structure object if valid, None otherwise
    """
    try:
        structure = Structure.from_file(str(cif_path))
        return structure
    except Exception as e:
        print(f"Invalid CIF {cif_path.name}: {e}")
        return None


def batch_convert(
    input_dir: Path,
    output_dir: Path,
    validate: bool = True,
    recursive: bool = True,
) -> None:
    """
    Batch convert CIF files to PNG images.

    Args:
        input_dir: Directory containing CIF files
        output_dir: Directory to save PNG files
        validate: Whether to validate CIF with pymatgen before rendering
        recursive: Whether to recursively search subdirectories
    """
    if not OVITO_AVAILABLE:
        print("ERROR: OVITO is required. Install with: pip install ovito")
        return

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all CIF files (recursive or not)
    if recursive:
        cif_files = sorted(input_dir.rglob("*.cif"))
    else:
        cif_files = sorted(input_dir.glob("*.cif"))

    if not cif_files:
        print(f"No CIF files found in {input_dir}")
        return

    print(f"Found {len(cif_files)} CIF files")

    success_count = 0
    failed_files = []

    for cif_path in cif_files:
        # Compute relative path to maintain directory structure
        rel_path = cif_path.relative_to(input_dir)
        print(f"Processing {rel_path}...", end=" ")

        # Optional validation with pymatgen
        if validate:
            structure = validate_cif_with_pymatgen(cif_path)
            if structure is None:
                print("FAILED (invalid CIF)")
                failed_files.append(str(rel_path))
                continue

        # Create output path maintaining directory structure
        output_path = output_dir / rel_path.parent / f"{cif_path.stem}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Render with OVITO
        success = render_cif_with_ovito(cif_path, output_path)

        if success:
            print(f"OK -> {output_path.relative_to(output_dir)}")
            success_count += 1
        else:
            print("FAILED (render error)")
            failed_files.append(str(rel_path))

    # Summary
    print(f"\n{'='*60}")
    print(f"Conversion complete: {success_count}/{len(cif_files)} successful")
    if failed_files:
        print(f"Failed files ({len(failed_files)}):")
        for fname in failed_files:
            print(f"  - {fname}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert CIF files to PNG images using OVITO"
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing CIF files",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to save PNG files",
    )
    parser.add_argument(
        "--no_validate",
        action="store_true",
        help="Skip pymatgen validation",
    )

    args = parser.parse_args()

    batch_convert(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        validate=not args.no_validate,
    )


if __name__ == "__main__":
    main()
