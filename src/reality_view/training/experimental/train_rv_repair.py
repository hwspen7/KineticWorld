#!/usr/bin/env python
"""Train RV-Repair, our own repair model, from scratch on withheld-camera pairs.

Pairs come from `python -m reality_view capture --hold_out CAM --view_cam CAM --pairs DIR`:
  NNNNN_render.jpg (map render from the withheld camera), _target.jpg (its real photo), _alpha.png, _depth.npy

  python src/reality_view/training/experimental/train_rv_repair.py --pairs ~/data/repair_pairs/train --val ~/data/repair_pairs/val --name rvrepair_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reality_view.data.repair_dataset import CROP, Pairs, match_exposure  # noqa: E402,F401
from reality_view.rendering.refinement.losses import DinoPerceptual, PatchDisc  # noqa: E402
from reality_view.experimental.rv_repair import RVRepair  # noqa: E402
from reality_view.runtime.system.run_dir import make_run_dir  # noqa: E402
from reality_view.runtime.system.thermal import board_temp_c  # noqa: E402


def hot() -> float:
    return board_temp_c()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--name", default="rvrepair")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gan_from", type=int, default=5000)
    ap.add_argument("--w_perc", type=float, default=1.0)
    ap.add_argument("--w_gan", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument(
        "--mask_loss",
        action="store_true",
        help="learn only where the render and the photo show the same thing",
    )
    ap.add_argument("--agree", type=float, default=0.12)
    ap.add_argument("--w_out", type=float, default=0.03)
    ap.add_argument("--duty", type=float, default=float(os.environ.get("RV_DUTY", 0.6)))
    ap.add_argument("--resume")
    args = ap.parse_args()

    run = make_run_dir(args.name, vars(args))
    log = logging.getLogger("train")
    dev = torch.device("cuda")
    tr, va = Pairs(args.pairs, True), Pairs(args.val, False)
    log.info(f"train {len(tr)} pairs, val {len(va)} pairs")
    tl = DataLoader(
        tr,
        batch_size=args.batch,
        shuffle=True,
        num_workers=6,
        drop_last=True,
        persistent_workers=True,
    )
    G, D, P = RVRepair().to(dev), PatchDisc().to(dev), DinoPerceptual().to(dev)
    log.info(f"generator {sum(p.numel() for p in G.parameters()) / 1e6:.1f} M params")
    og = torch.optim.AdamW(G.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    od = torch.optim.AdamW(D.parameters(), lr=args.lr, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        og, max_lr=args.lr, total_steps=args.steps, pct_start=0.03
    )
    step = 0
    ck = Path(args.resume).expanduser() if args.resume else run / "last.pt"
    if args.resume and ck.exists():
        s = torch.load(ck, map_location=dev)
        G.load_state_dict(s["G"])
        D.load_state_dict(s["D"])
        og.load_state_dict(s["og"])
        od.load_state_dict(s["od"])
        sched.load_state_dict(s["sched"])
        step = s["step"]
        log.info(f"resumed from {ck} at step {step}")

    def save(path):
        torch.save(
            {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "og": og.state_dict(),
                "od": od.state_dict(),
                "sched": sched.state_dict(),
                "step": step,
            },
            path,
        )

    @torch.no_grad()
    def validate():
        G.eval()
        l1_in, l1_out, pc_in, pc_out, n, rows = 0.0, 0.0, 0.0, 0.0, 0, []
        idx = np.linspace(0, len(va) - 1, min(len(va), 48)).astype(int)
        for j, i in enumerate(idx):
            b = {k: v[None].to(dev) for k, v in va[int(i)].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = G(RVRepair.make_input(b["render"], b["alpha"], b["depth"])).float().clamp(0, 1)
                pc_in += P(b["render"], b["target"]).item()
                pc_out += P(y, b["target"]).item()
            l1_in += (b["render"] - b["target"]).abs().mean().item()
            l1_out += (y - b["target"]).abs().mean().item()
            n += 1
            if j % 8 == 0:
                rows.append(torch.cat([b["render"][0], y[0], b["target"][0]], 2))
        img = (torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(
            str(run / f"val_{step:06d}.jpg"),
            cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA),
        )
        G.train()
        return {
            "step": step,
            "l1_render": l1_in / n,
            "l1_ours": l1_out / n,
            "perc_render": pc_in / n,
            "perc_ours": pc_out / n,
        }

    hist, t0 = [], time.time()
    while step < args.steps:
        for b in tl:
            if step >= args.steps:
                break
            ts = time.time()
            while hot() > 84:  # shared machine: wait instead of being frozen mid-step
                time.sleep(5)
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            x = RVRepair.make_input(b["render"], b["alpha"], b["depth"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = G(x).float()
                # Loss weight: 1 where the map covers the view AND the render shows the same thing as the photo at
                # coarse scale. Elsewhere the photo holds content the map never had (a car only the withheld camera
                # saw, a region nobody saw): learning it would teach the model to invent, so those pixels only keep
                # a small weight. A repair must not change what is there.
                if args.mask_loss:
                    cover = F.avg_pool2d(b["alpha"], 33, 1, 16) > 0.5
                    agree = (
                        F.avg_pool2d(
                            (b["target"] - b["render"]).abs().mean(1, keepdim=True), 33, 1, 16
                        )
                        < args.agree
                    )
                    w = (cover & agree).float().clamp(min=args.w_out)
                else:
                    w = torch.ones_like(b["alpha"])
                l1 = (torch.sqrt((y - b["target"]) ** 2 + 1e-6) * w).sum() / (w.sum() * 3)
                # feature loss on the whole crop at half size (layout) and on a random full-size window (texture);
                # random offsets so the 14-pixel patch grid of the feature net does not print into the picture
                yc = y.clamp(0, 1) * w + b["target"] * (1 - w)
                tc = b["target"]
                oy, ox = np.random.randint(0, CROP - 224 + 1, 2)
                hy, hx = np.random.randint(0, 15, 2)
                perc = 0.5 * P(
                    F.avg_pool2d(yc, 2)[..., hy : hy + 238, hx : hx + 238],
                    F.avg_pool2d(tc, 2)[..., hy : hy + 238, hx : hx + 238],
                ) + 0.5 * P(
                    yc[..., oy : oy + 224, ox : ox + 224], tc[..., oy : oy + 224, ox : ox + 224]
                )
                loss = l1 + args.w_perc * perc
                gan = step >= args.gan_from
                if gan:
                    g_adv = -D(yc).float().mean()
                    loss = loss + args.w_gan * g_adv
            og.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            og.step()
            sched.step()
            if step >= args.gan_from - 500:  # the discriminator warms up shortly before it is used
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d_loss = (
                        F.relu(1 - D(b["target"]).float()).mean()
                        + F.relu(1 + D(yc.detach()).float()).mean()
                    )
                od.zero_grad(set_to_none=True)
                d_loss.backward()
                od.step()
            step += 1
            if step % 100 == 0:
                log.info(
                    f"step {step}/{args.steps} l1 {l1.item():.4f} perc {perc.item():.4f}"
                    + (f" g_adv {g_adv.item():.3f} d {d_loss.item():.3f}" if gan else "")
                    + f" {(time.time() - t0) / 100:.2f}s/step {hot():.0f}C"
                )
                t0 = time.time()
            if step % args.every == 0 or step == args.steps:
                m = validate()
                hist.append(m)
                log.info(f"val {m}")
                (run / "metrics.json").write_text(json.dumps(hist, indent=2))
                save(run / "last.pt")
                torch.save(G.state_dict(), run / "repair.pt")
            if args.duty < 1:  # duty cycle: keeps the board cool next to other jobs
                time.sleep((time.time() - ts) * (1 / args.duty - 1))
    log.info(f"done: {run}")


if __name__ == "__main__":
    main()
