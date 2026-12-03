"""Generate side-by-side diagnostics from the original public FITS exposures."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

from astroscout.sungrazer import load


def review(track, roots, output):
    camera = track["camera"]
    observed = {entry["frame"]: entry for entry in track["observations"]}
    files = {p.name: p for root in roots for p in sorted((root / camera).glob("*.fit*"))}
    files.update({p.name: p for root in roots for p in sorted((root / camera).glob("*.fts"))})
    frames, rejected = {}, {}
    for name, path in files.items():
        try:
            frames[name] = load(path, camera)
        except (ValueError, KeyError, OSError) as error:
            rejected[name] = str(error)
    originals = [frames[name] for name in observed]
    for frame in originals:
        if frame.digest != observed[frame.name]["sha256"]:
            raise ValueError(f"original exposure checksum mismatch: {frame.name}")
    reference = originals[0]
    frames = sorted((f for f in frames.values() if f.group == reference.group), key=lambda f: f.t)
    fit_times = np.array([(f.t-reference.t)/3600 for f in originals])
    positions = np.array([[o["solar_x_arcsec"], o["solar_y_arcsec"]] for o in observed.values()])
    coefficients = np.linalg.lstsq(np.column_stack([np.ones_like(fit_times), fit_times]), positions, rcond=None)[0]

    cx, cy = reference.pixel(*positions[0])
    yy, xx = np.mgrid[-18:19, -18:19].astype(float)
    solar_x, solar_y = reference.world(xx+cx, yy+cy)
    cuts = []
    roundtrip = []
    for f in frames:
        x, y = f.pixel(solar_x, solar_y)
        data = map_coordinates(f.data, [y, x], order=1, mode="constant", cval=np.nan, prefilter=False)
        if camera.startswith("ccor"):
            data[data == 0] = np.nan
        cuts.append(data)
        # Inverse consistency only. This does not test external astrometric accuracy.
        a, b = f.world(x, y)
        roundtrip.append(float(np.nanmax(np.hypot(a-solar_x,b-solar_y))))
    cuts = np.array(cuts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        difference = cuts - np.nanmedian(cuts, axis=0)

    rows = []
    for n, f in enumerate(frames):
        t = (f.t-reference.t)/3600
        measured = observed.get(f.name)
        xy = tuple(measured[k] for k in ("solar_x_arcsec","solar_y_arcsec")) if measured else coefficients[0]+t*coefficients[1]
        u, v = reference.pixel(*xy)
        u, v = float(u)-cx, float(v)-cy
        x, y = f.pixel(*xy)
        patch = difference[n]
        d = np.hypot(xx-u, yy-v)
        sky = patch[(d>=5)&(d<=11)]
        med = np.nanmedian(sky)
        mad = 1.4826*np.nanmedian(abs(sky-med))
        peak = np.nanmax(np.where(d<=2.1, patch, np.nan))
        trough = np.nanmin(np.where(d<=3.1, patch, np.nan))
        ra, dec = None, None
        if camera.startswith("ccor") and f.header.get("CTYPE1A", "").startswith("RA"):
            ra, dec = map(float, WCS(f.header, key="A", naxis=2).pixel_to_world_values(x,y))
        rows.append(dict(frame=f.name, midpoint_utc=datetime.fromtimestamp(f.t,timezone.utc).isoformat(),
                         measured=bool(measured), t_hour=t, x_fits=float(x)+1, y_fits=float(y)+1,
                         offset_x=u, offset_y=v, solar_x_arcsec=float(xy[0]), solar_y_arcsec=float(xy[1]),
                         ra_deg=ra, dec_deg=dec,
                         peak_local_mad=float((peak-med)/mad) if mad>0 else None,
                         trough_local_mad=float((trough-med)/mad) if mad>0 else None,
                         sha256=f.digest))
    with (output/f"{camera}-coordinates.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    selected = [i for i,r in enumerate(rows) if r["measured"]]
    omitted = [i for i,r in enumerate(rows) if not r["measured"]]
    for name, indices in (("original", selected), ("adjacent", omitted)):
        if not indices:
            continue
        fig, axes = plt.subplots(2, len(indices), figsize=(2.5*len(indices),5), squeeze=False, layout="constrained")
        for col,n in enumerate(indices):
            for row, image in enumerate((cuts[n], difference[n])):
                center = np.nanmedian(image)
                stretch = 1.4826*np.nanmedian(abs(image-center))
                ax=axes[row,col]
                ax.imshow(image, origin="lower", extent=(-18.5,18.5,-18.5,18.5), cmap="gray",
                          vmin=center-(3 if row else 2)*stretch, vmax=center+(7 if row else 4)*stretch)
                ax.add_patch(plt.Circle((rows[n]["offset_x"],rows[n]["offset_y"]), 3.2,
                                       ec="tab:orange", fc="none", lw=.8))
                ax.set_title(rows[n]["midpoint_utc"][5:16].replace("T"," "),fontsize=9)
                ax.set_xticks([-10,0,10])
                ax.set_yticks([-10,0,10] if col==0 else [])
        axes[0,0].set_ylabel("registered science")
        axes[1,0].set_ylabel("science minus temporal median")
        fig.suptitle(f"{camera.upper()} {name}: same helioprojective field, native-pixel spacing")
        fig.savefig(output/f"{camera}-{name}.png",dpi=155)
        plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(8,3.2),layout="constrained")
    for axis,key,label in zip(axes,("solar_x_arcsec","solar_y_arcsec"),("Solar X (arcsec)","Solar Y (arcsec)")):
        axis.plot([r["t_hour"] for r in rows],[r[key] for r in rows],"--",color="gray",lw=.8)
        axis.scatter([rows[i]["t_hour"] for i in selected],[rows[i][key] for i in selected],s=17)
        axis.set(xlabel="Hours since first marked exposure", ylabel=label)
    fig.savefig(output/f"{camera}-trajectory.png",dpi=145)
    plt.close(fig)
    return dict(camera=camera, original=len(originals), compatible=len(frames), rejected=rejected,
                velocity_solar_arcsec_hour=coefficients[1].tolist(),
                wcs_inverse_residual_arcsec=max(roundtrip),
                alternate_celestial_center=[rows[selected[0]]["ra_deg"], rows[selected[0]]["dec_deg"]],
                detection_rows=[rows[i] for i in selected], other_rows=[rows[i] for i in omitted])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("raw_directories",type=Path,nargs="+")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    tracks=json.loads(args.manifest.read_text(encoding="utf-8"))["tracks"]
    results=[review(t,args.raw_directories,args.output) for t in tracks]
    (args.output/"measurements.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
