import signac
import numpy
import gsd.hoomd
import math
import numpy as np


def init(job):
    frame = gsd.hoomd.Frame()
    frame.particles.N = job.sp.N
    frame.particles.types = ["A", "B", "C", "D"]            #A, B: Active ; C, D: Passive
    frame.particles.typeid = np.zeros(job.sp.N)

    # alpha = 0.10                                          #Ratio of Active to Passive Particles
    
    n1 = int((job.sp.alpha * (job.sp.N/2)))                     #Number of Active Particles of a given size
    n2 = int(job.sp.N/2 - n1)                                        #Number of Passive Particles of a given size

    r_b = 0.5     #Size of the big particles
    r_s = math.sqrt(2)*0.5     #Size of the small particles
    L = math.cbrt((job.sp.N * 0.5 * (4.0/3.0) * math.pi * r_b**3 + job.sp.N * 0.5 *
                  4.0/3.0 * math.pi * r_s**3) / job.sp.phi)   # 
    
    frame.configuration.box = [L, L, L, 0, 0, 0]
    frame.particles.typeid = [0] * n1 + [1] * n1 + [2] * n2 + [3] * n2
    frame.particles.position = np.random.uniform(
        low=-L/2, high=L/2, size=(job.sp.N, 3))
    with gsd.hoomd.open(job.fn("initial.gsd"), "w") as traj:
        traj.append(frame)
    job.document['initialized'] = True
    job.document['totalsteps'] = int(10**(-job.sp.shear+1)/job.sp.dt)


project = signac.init_project()
for shearpower in numpy.linspace(-6.0, -2.0, 5):
    for phi in np.linspace(0.6, 0.74, 8):
        for alpha in np.linspace(0.1, 0.9, 9):
            for idx in range(1):
                sp = {"shear": shearpower, "kT": 10**(-4),
                "phi": phi, "Pe": 10.0, "N": 1000, "dt": 0.01, "alpha": alpha, "idx": idx}
                job = project.open_job(sp).init()
                init(job)
      
