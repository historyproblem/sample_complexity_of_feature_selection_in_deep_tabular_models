"""Three fresh adaptive Gumbel/ST searches; recovery requires a separate launch."""
import run_stochastic_st_full4 as launcher
from run_stochastic_st_followup import ROOT

DEFAULT_CONFIG = ROOT / "configs/experiment/pruning_v3/stochastic_st_large_search3.yaml"


def main(argv=None):
    return launcher.main(argv, default_config=DEFAULT_CONFIG, default_stage="search")


if __name__ == "__main__":
    main()
