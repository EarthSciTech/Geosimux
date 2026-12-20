"""Command line: ``geosimux-mp CASE.yaml [--out DIR] [--strict-units]``.

Runs a material-point case and writes ``history.csv``, ``manifest.json`` and
``diagnostics.jsonl`` to the output directory.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from geosimux.config.loader import load_case
from geosimux.config.schema import MaterialPointCase, channel_dimension, resolve_wave_values
from geosimux.constitutive.parameters import DEFAULT_REFERENCE_TEMPERATURE
from geosimux.constitutive.registry import build_model
from geosimux.core.errors import GeosimuxError
from geosimux.driver.material_point import MaterialPointDriver
from geosimux.io.diagnostics import DiagnosticsWriter
from geosimux.io.manifest import build_manifest, write_manifest
from geosimux.loading.waveforms import Waveform, waveform_from_config
from geosimux.solvers.time_control import TimeStepPolicy


def build_driver(
    case: MaterialPointCase, material_cfg: object, *, strict: bool = False
) -> MaterialPointDriver:
    """Driver for a validated material-point case."""
    from geosimux.config.schema import MaterialConfig

    assert isinstance(material_cfg, MaterialConfig)
    channels: dict[str, Waveform] = {}
    for ch in case.loading:
        si = resolve_wave_values(ch.waveform, channel_dimension(ch.target), strict=strict)
        channels[ch.target] = waveform_from_config(ch.waveform, si)
    t_ref = material_cfg.thermal.T0 if material_cfg.thermal else DEFAULT_REFERENCE_TEMPERATURE
    return MaterialPointDriver(
        build_model(material_cfg),
        {str(comp): mode for comp, mode in case.control.items()},
        channels,
        biot_alpha=material_cfg.biot_alpha,
        reference_temperature=t_ref,
    )


def policy_from_case(case: MaterialPointCase) -> TimeStepPolicy:
    t = case.time
    return TimeStepPolicy(
        dt_initial=t.dt_initial,
        dt_min=t.dt_min,
        dt_max=t.dt_max,
        growth=t.growth,
        cut=t.cut,
        dt_after_breakpoint=t.dt_after_breakpoint,
        target_iterations=t.target_newton_iterations,
        max_iterations=t.max_newton_iterations,
        max_dgamma=t.max_dgamma,
        max_recovery_increment=t.max_recovery_increment,
        max_dslip=t.max_dslip,
        max_dp=t.max_dp,
        max_dT=t.max_dT,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geosimux-mp", description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument(
        "--out", type=Path, default=None, help="output directory (default: case output.directory)"
    )
    parser.add_argument(
        "--strict-units", action="store_true", help="reject bare numbers for dimensional quantities"
    )
    args = parser.parse_args(argv)
    try:
        loaded = load_case(args.case, strict_units=args.strict_units)
        case = loaded.case
        if not isinstance(case, MaterialPointCase):
            raise GeosimuxError("geosimux-mp runs material_point cases only")
        material = loaded.materials["point"]
        out = args.out or (loaded.path.parent / case.output.directory / case.case_id)
        out.mkdir(parents=True, exist_ok=True)
        driver = build_driver(case, material, strict=args.strict_units)
        with DiagnosticsWriter(out / "diagnostics.jsonl") as diag:
            result = driver.run(policy_from_case(case), case.time.t_end)
            for t, dg, its in zip(
                result.time, result.dgamma, result.newton_iterations, strict=True
            ):
                diag.write(t=t, dgamma=dg, newton_iterations=its, accepted=True)
            for reason in result.report.rejection_reasons if result.report else []:
                diag.write(accepted=False, reason=reason)
        units = {v.name: v.units for v in driver.model.state_spec.variables}
        result.to_csv(out / "history.csv", units)
        manifest = build_manifest(
            case_path=loaded.path,
            config=loaded.raw,
            material_paths={"point": loaded.path.parent / case.material},
            extra={
                "accepted_steps": len(result.time) - 1,
                "rejected_steps": result.report.n_rejected if result.report else 0,
            },
        )
        write_manifest(out / "manifest.json", manifest)
    except (GeosimuxError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{case.case_id}: {len(result.time) - 1} steps accepted, "
        f"{result.report.n_rejected if result.report else 0} rejected -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
