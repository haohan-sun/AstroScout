"""Validate supplied celestial solutions and invoke a locally configured solve-field."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def read_solution(path: Path) -> WCS:
    with fits.open(path, memmap=False) as hdus:
        for hdu in hdus:
            solution = WCS(hdu.header, hdus).celestial
            if solution.has_celestial and np.isfinite(solution.pixel_scale_matrix).all():
                determinant = float(np.linalg.det(solution.pixel_scale_matrix))
                if determinant != 0:
                    return solution
    raise ValueError(f"No finite invertible celestial WCS in {path}")


def solve_field(
    image: Path, output: Path, *, executable: str = "solve-field",
    index_config: Path | None = None, timeout: int = 180,
) -> WCS:
    """Fit a WCS using an already-installed engine and index configuration."""
    solver = shutil.which(executable)
    if solver is None:
        raise FileNotFoundError(f"Astrometry.net executable is unavailable: {executable}")
    image = image.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="solve-", dir=output) as temp:
        work = Path(temp)
        solution = work / "solution.wcs"
        command = [solver, "--no-plots", "--no-verify", "--new-fits", "none", "--dir", str(work),
                   "--wcs", str(solution)]
        if index_config is not None:
            command += ["--backend-config", str(index_config.resolve(strict=True))]
        completed = subprocess.run([*command, str(image)], cwd=work, capture_output=True,
                                   text=True, timeout=timeout, check=False)
        if completed.returncode or not solution.is_file():
            raise RuntimeError(f"Plate solving failed for {image.name}: {completed.stderr.strip()[-1500:]}")
        wcs = read_solution(solution)
        shutil.copyfile(solution, output / f"{image.stem}.wcs")
    return wcs
