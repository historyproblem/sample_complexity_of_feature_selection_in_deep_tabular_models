"""Four Gumbel-ST searches and eight paired recoveries; test after each recovery."""
from run_stochastic_st_full4 import main
from run_stochastic_st_followup import ROOT


if __name__ == "__main__":
    main(default_config=ROOT / "configs/experiment/pruning_v3/stochastic_st_inheritance4.yaml")
