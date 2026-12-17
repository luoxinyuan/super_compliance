from simulation import *
sim=Simulation('dual12')
for name in sim.models:
    sim.select(name)
    z=np.zeros_like(sim.forces)
    for i in range(2000):
        sim.step(z)
    print(name,sim.data.qpos[:3],sim.first_fall,flush=True)
    assert sim.first_fall is None
