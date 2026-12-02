"""Pressure-driven Darcy flow through two horizontal layers."""

import argparse
from pathlib import Path

import numpy as np
import sympy
import underworld3 as uw


def solve(resolution=20, *, permeability_field="piecewise", mesh_type="simplex", gravity=0.0):
    """Return sampled pressures and Darcy velocities and their exact references."""
    bottom, top = -1.0, 0.0
    interface, pressure_drop = -0.25, 0.5
    k_lower, k_upper = 1e-4, 1.0
    bounds = dict(minCoords=(-1.0, bottom), maxCoords=(0.0, top), qdegree=2)
    if mesh_type == "quad":
        mesh = uw.meshing.StructuredQuadBox(elementRes=(resolution, resolution), **bounds)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(
            cellSize=1 / resolution, regular=False, **bounds
        )

    pressure = uw.discretisation.MeshVariable("P", mesh, 1, degree=2)
    velocity = uw.discretisation.MeshVariable("U", mesh, mesh.dim, degree=1)
    exact = uw.analytic.TwoLayerDarcy(
        mesh,
        k_lower=k_lower,
        k_upper=k_upper,
        interface=interface,
        pressure_drop=pressure_drop,
        gravity=gravity,
        bottom=bottom,
        top=top,
    )
    permeability = sympy.Piecewise((k_lower, mesh.X[1] < interface), (k_upper, True))
    if permeability_field == "swarm":
        swarm = uw.swarm.Swarm(mesh)
        material = uw.swarm.IndexSwarmVariable(
            "M", swarm, indices=2, proxy_continuous=False
        )
        swarm.populate(fill_param=2)
        with swarm.access(material):
            material.data[:, 0] = (swarm.data[:, 1] >= interface).astype(int)
        permeability = k_lower * material.sym[0] + k_upper * material.sym[1]

    darcy = uw.systems.SteadyStateDarcy(mesh, pressure, velocity)
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability = permeability
    darcy.constitutive_model.Parameters.s = sympy.Matrix([[0, -gravity]])
    darcy.f = 0.0
    darcy.add_dirichlet_bc(0.0, "Top")
    darcy.add_dirichlet_bc(pressure_drop, "Bottom")
    darcy.tolerance = 1e-8
    darcy.solve()

    depth = np.linspace(bottom + 0.01, top - 0.01, 99)
    points = np.column_stack((np.full_like(depth, -0.5), depth))
    numerical_pressure = np.asarray(
        uw.function.global_evaluate(pressure.sym[0], points)
    ).reshape(-1)
    vertical_flux = np.asarray(
        uw.function.global_evaluate(velocity.sym[1], points)
    ).reshape(-1)
    exact_pressure = np.asarray(exact.evaluate("solution", points)).reshape(-1)
    return np.column_stack(
        (depth, numerical_pressure, exact_pressure, vertical_flux, np.full_like(depth, float(exact.flux)))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", default=20, type=int, help="Elements per side or inverse cell size")
    parser.add_argument("--mesh", default="simplex", choices=("simplex", "quad"))
    parser.add_argument("--permeability", default="piecewise", choices=("piecewise", "swarm"))
    parser.add_argument("--gravity", default=0.0, type=float, help="Gravity term in the Darcy flux law")
    parser.add_argument("--output", default=Path("darcy-profile.csv"), type=Path)
    args = parser.parse_args()
    if args.resolution < 4:
        parser.error("--resolution must be at least 4")
    data = solve(
        args.resolution,
        permeability_field=args.permeability,
        mesh_type=args.mesh,
        gravity=args.gravity,
    )
    if uw.mpi.rank == 0:
        np.savetxt(
            args.output,
            data,
            delimiter=",",
            header="y,pressure,exact_pressure,vertical_flux,exact_vertical_flux",
            comments="",
        )
        print(f"Maximum pressure error: {np.max(np.abs(data[:, 1] - data[:, 2])):.6g}")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
