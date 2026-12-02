"""Isaac Lab's skrl training, with the policy's action head started at zero: for residual tasks.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/train_residual.py --rl_library skrl --task Usv-Refuel-Residual-v0 ...

Same arguments, logs and checkpoints as scripts/reinforcement_learning/train.py. The one difference: once skrl has
built the networks, the last linear layer that outputs the actions (mean head) gets zero weights and bias, so the
first policy outputs exactly 0 everywhere and a residual task starts as its baseline. With the default random
initialisation the head outputs ~+-0.35 depending on the observation (x 0.5 residual scale: ~+-0.17 thrust and
turn), which made refuel residual run 1 worse than its baseline from the first checkpoint (bug_log 2026-12-01).
The exploration noise (initial_log_std in the agent yaml) is untouched.
"""

import sys

import warp as wp

wp.config.enable_backward = False                      # as train.py: set before anything defines Warp kernels


def zero_action_head(model, num_actions: int) -> str:
    import torch

    heads = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == num_actions]
    if not heads:
        raise RuntimeError(f"no Linear layer with {num_actions} outputs in the policy")
    head = heads[-1]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    return f"Linear({head.in_features} -> {head.out_features})"


def patch_runner() -> None:
    from skrl.utils.runner.torch import Runner

    original = Runner.__init__

    def init(self, env, cfg):
        original(self, env, cfg)
        policy = self.agent.models["policy"]
        n = env.action_space.shape[-1]
        print(f"[train_residual] zeroed the policy's action head {zero_action_head(policy, n)}: the first policy "
              f"outputs 0 (the baseline)", flush=True)

    Runner.__init__ = init


if __name__ == "__main__":
    patch_runner()
    from isaaclab_rl.entrypoints import run_train_cli

    raise SystemExit(run_train_cli(sys.argv[1:]))
