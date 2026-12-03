"""Four constant-lambda full60+90 models, official test after every recovery."""
from run_stochastic_st_full4 import main
from run_stochastic_st_followup import ROOT

if __name__ == "__main__":
    main(default_config=ROOT / "configs/experiment/pruning_v3/stochastic_st_fixed4.yaml")
