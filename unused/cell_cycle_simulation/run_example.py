import pandas as pd
import matplotlib.pyplot as plt
from .models.concurrent_constriction_linear_model import *
from .configuration import SimulationConfig
from .factory import create_sim
from . import simple_simulation

# todo: 1. make simpler sim-run interface
# todo: 2. make data-extraction interface
# ideally it should look like:
# sim = sim_maker(...)
# cells = sim.run()
# extract_data(cells)
# statistical analyze
# learn jupyter notebook

initial_cell_kwargs = \
    {
        "cell_type": CellType.CCL,
        "size": 10.0,
        "birth_time": 0.0,
        "num_origins": 1,
    }

initial_event_kwargs = \
    {
        "event_type": EventType.CCL_BOOTSTRAP,
        "event_time": 0.0
    }

# region config 1
config = SimulationConfig \
        (
        cell_manager_type=ManagerType.LINEAGE,
        max_generations=1000,
        max_generation_size=1,

        double_time=10.0,
        C_D=110.0,
        sig_CD=0,

        sig_tii=5.0,
        delta_per_origin=10.0,
        delta_bd=10.0,
        sig_tbd=5.0,

        a_bc=1, b_bc=6, s_bc=1,
        a_cd=1, b_cd=4, s_cd=1,
        a_ic=1, b_ic=2, s_ic=0.5,
        a_ii=1, b_ii=14, s_ii=0.5,
        vi_0=14
    )
# endregion

# region config2
config2 = SimulationConfig \
        (
        max_generations=100,

        a_bc=0.5, b_bc=4, s_bc=0.5,
        a_cd=1, b_cd=6, s_cd=0.5,
        a_ic=0.5, b_ic=1, s_ic=0.5,
        a_ii=1, b_ii=14, s_ii=1,
        vi_0=14, vb_0=10
    )
# endregion
def main():
    # sizes_df = simple_simulation.run_simulation(config2)
    sim = create_sim(config, initial_cell_kwargs, initial_event_kwargs)
    cells = sim.run().ravel()

    df = pd.DataFrame([{"cell_index": cell.index, **cell.sizes} for cell in cells])
    sizes_df = df.set_index("cell_index")

    sizes_df.plot()
    plt.show()


if __name__ == "__main__":
    main()
