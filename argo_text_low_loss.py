"""Text-only ARGO runner with the same low-loss bootstrap as Fixed."""
import sys
import argo.selectors.stage1_low_loss as stage1
from fixed_text_low_loss import run_stage1_low_loss_warmup
from run_paper_reproduction import main

if __name__ == "__main__":
    stage1.run_stage1_low_loss_warmup = run_stage1_low_loss_warmup
    sys.argv.extend(["--stage1-selection", "low_loss"])
    main()
