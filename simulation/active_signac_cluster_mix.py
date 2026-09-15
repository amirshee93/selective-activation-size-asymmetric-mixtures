#!/usr/bin/env python3
"""HOOMD-blue + signac-flow engine for selective activation under Lees–Edwards shear.

Matches Methods: overdamped ABPs, Morse truncated at r0, size-independent mobility
mu=1, Dr = 3 kT / a0^2 with a0 = 2 R0, Pe = v0 / (a0 Dr).
"""
from __future__ import annotations

import math
import random

import hoomd
from flow import FlowProject

CLUSTER_JOB_WALLTIME = 30
HOOMD_RUN_WALLTIME_LIMIT = CLUSTER_JOB_WALLTIME * 3600 - 1800
R0 = 0.5
A0 = 2.0 * R0
KAPPA = 0.01


def _morse_params(r0, kappa=KAPPA):
    d0 = 1.0 / (math.exp(2.0 * kappa * r0) - 2.0 * math.exp(kappa * r0) + 1.0)
    return dict(D0=d0, alpha=kappa, r0=r0)


def create_simulation(job):
    cpu = hoomd.device.CPU()
    sim = hoomd.Simulation(device=cpu, seed=random.randrange(0, 10000))

    alpha = float(job.sp.number_ratio)
    beta = float(job.sp.size_ratio)
    rA = R0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    rB = math.sqrt(2.0) * rA
    rC = beta * rA
    rD = math.sqrt(2.0) * rC
    aA, aB, aC, aD = 2.0 * rA, 2.0 * rB, 2.0 * rC, 2.0 * rD

    nl = hoomd.md.nlist.Cell(buffer=0.4)
    morse = hoomd.md.pair.Morse(nlist=nl, mode="shift")
    pairs = {
        ("A", "A"): aA,
        ("B", "B"): aB,
        ("C", "C"): aC,
        ("D", "D"): aD,
        ("A", "B"): 0.5 * (aA + aB),
        ("A", "C"): 0.5 * (aA + aC),
        ("A", "D"): 0.5 * (aA + aD),
        ("B", "C"): 0.5 * (aB + aC),
        ("B", "D"): 0.5 * (aB + aD),
        ("C", "D"): 0.5 * (aC + aD),
    }
    for pair, r0 in pairs.items():
        morse.params[pair] = _morse_params(r0)
        morse.r_cut[pair] = r0

    kT = float(job.sp.kT)
    pe = float(job.sp.Pe)
    dr = 3.0 * kT / A0**2
    v0 = pe * A0 * dr

    active_a = hoomd.md.force.Active(filter=hoomd.filter.Type(["A"]))
    active_a.active_force["A"] = (v0, 0, 0)
    active_a.active_torque["A"] = (0, 0, 0)
    sim.operations += active_a.create_diffusion_updater(trigger=1, rotational_diffusion=dr)

    active_b = hoomd.md.force.Active(filter=hoomd.filter.Type(["B"]))
    active_b.active_force["B"] = (v0, 0, 0)
    active_b.active_torque["B"] = (0, 0, 0)
    sim.operations += active_b.create_diffusion_updater(trigger=1, rotational_diffusion=dr)

    integrator = hoomd.md.Integrator(dt=float(job.sp.dt))
    integrator.forces.append(morse)
    integrator.forces.append(active_a)
    integrator.forces.append(active_b)
    bd = hoomd.md.methods.Brownian(filter=hoomd.filter.All(), kT=kT)
    bd.gamma["A"] = 1.0
    bd.gamma["B"] = 1.0
    bd.gamma["C"] = 1.0
    bd.gamma["D"] = 1.0
    integrator.methods.append(bd)
    sim.operations.integrator = integrator
    return sim


class Project(FlowProject):
    pass


@Project.pre.true("initialized")
@Project.post.true("equilibrated")
@Project.operation(directives={"memory": "8g", "walltime": CLUSTER_JOB_WALLTIME})
def equilibrate(job):
    sim = create_simulation(job)
    sim.create_state_from_gsd(filename=job.fn("initial.gsd"))
    sim.run(int(1000 / float(job.sp.dt)))
    hoomd.write.GSD.write(state=sim.state, mode="xb", filename=job.fn("equilibrium.gsd"))
    job.document["equilibrated"] = True
    job.document["equil_step"] = sim.timestep


@Project.pre.true("equilibrated")
@Project.post(
    lambda job: job.document.get("timestep", 0) - job.document["equil_step"]
    >= job.document["totalsteps"]
)
@Project.operation(directives={"memory": "8g", "walltime": CLUSTER_JOB_WALLTIME})
def shear(job):
    end_step = job.document["equil_step"] + job.document["totalsteps"]
    sim = create_simulation(job)
    if job.isfile("restart.gsd"):
        sim.create_state_from_gsd(filename=job.fn("restart.gsd"))
    else:
        sim.create_state_from_gsd(filename=job.fn("equilibrium.gsd"))

    gdot = 10.0 ** float(job.sp.shear)
    total_strain = gdot * float(job.sp.dt) * job.document["totalsteps"]
    ramp = hoomd.variant.Ramp(
        A=0, B=1, t_start=job.document["equil_step"], t_ramp=job.document["totalsteps"]
    )
    shearramp = hoomd.variant.box.Interpolate(
        initial_box=[sim.state.box.Lx, sim.state.box.Ly, sim.state.box.Lz, 0, 0, 0],
        final_box=[
            sim.state.box.Lx,
            sim.state.box.Ly,
            sim.state.box.Lz,
            total_strain / sim.state.box.Ly,
            0,
            0,
        ],
        variant=ramp,
    )
    sim.operations.updaters.append(
        hoomd.update.BoxResize(trigger=hoomd.trigger.Periodic(1), box=shearramp)
    )

    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    logger_h5 = hoomd.logging.Logger(categories=["scalar", "sequence"])
    logger_h5.add(sim, quantities=["timestep", "walltime"])
    logger_h5.add(thermo, quantities=["pressure_tensor"])
    sim.operations.writers.append(
        hoomd.write.HDF5Log(
            trigger=hoomd.trigger.Periodic(max(1, int(job.document["totalsteps"] / 10000))),
            filename=job.fn("stresslog.h5"),
            mode="a",
            logger=logger_h5,
        )
    )
    sim.operations.writers.append(
        hoomd.write.GSD(
            filename=job.fn("trajectory.gsd"),
            trigger=hoomd.trigger.Periodic(max(1, int(job.document["totalsteps"] / 100))),
            mode="ab",
            filter=hoomd.filter.All(),
        )
    )

    try:
        while sim.timestep < end_step:
            sim.run(min(1e6, end_step - sim.timestep))
            if sim.device.communicator.walltime + sim.walltime >= HOOMD_RUN_WALLTIME_LIMIT:
                break
    finally:
        hoomd.write.GSD.write(state=sim.state, mode="wb", filename=job.fn("restart.gsd"))
    job.document["timestep"] = sim.timestep


if __name__ == "__main__":
    Project().main()
