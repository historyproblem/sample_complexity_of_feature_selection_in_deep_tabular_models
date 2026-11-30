"""Eight increasingly aggressive MobileNet search/recovery runs."""
from pathlib import Path

from run_mobilenet_six import main


if __name__ == "__main__":
    raise SystemExit(main(default_config=Path(__file__).resolve().parents[1] / "configs/mobilenet_eight_aggressive.json"))
