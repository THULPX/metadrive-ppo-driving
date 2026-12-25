"""Compare a frozen source policy and paired transfer checkpoints without training."""
import json
import numpy as np
import pandas as pd
from run import ROOT, PPO, torch, evaluate
import analyze as report


def main():
    torch.set_num_threads(1)
    results = ROOT / "results"
    out = results / "replay"
    figures = ROOT / "docs/images/transfer"
    figures.mkdir(exist_ok=True, parents=True)
    bench = ROOT / "benchmarks/transfer"
    bench.mkdir(exist_ok=True, parents=True)
    records = {}
    methods = ["scratch", "zero_shot", "warm_start"]
    labels = ["Random start + PPO", "Source only", "Warm start + PPO"]
    colors = ["#526b86", "#b36a28", "#008676"]
    for method in methods:
        src = results / ("main/reference-0" if method=="zero_shot" else f"transfer/{method}-0")
        dest = out / method
        dest.mkdir(exist_ok=True, parents=True)
        model = PPO.load(src / "policy.zip", device="cpu")
        evaluate(model, method, 0, dest, save_all=True)
        frame = pd.read_csv(dest / "eval.csv")
        if method != "zero_shot":
            pd.testing.assert_frame_equal(frame, pd.read_csv(src/"eval.csv"), rtol=1e-5, atol=1e-6)
        else:
            frame.to_csv(bench/"zero-shot.csv",index=False,float_format="%.7f")
            report.summaries(frame).to_csv(bench/"zero-shot-summary.csv",index=False,float_format="%.7f")
        records[method] = (frame, json.loads((dest/"trajectories.json").read_text()))
    df = records["warm_start"][0]
    choices = [df.index[df.success==1][0], df.index[df.collision==1][0]]
    fig,axes=report.plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,i in zip(axes, choices):
        scene=records["scratch"][1][i]
        for lane in scene["road"]:
            ax.plot(*np.asarray(lane).T,color="#b5c3d0",lw=.8)
        for m,label,color in zip(methods,labels,colors):
            row=records[m][1][i]
            assert row["road"]==scene["road"] and np.allclose(row["route"][0],scene["route"][0])
            xy=np.asarray(row["route"])
            ax.plot(*xy.T,lw=2.4,color=color,label=label)
            ax.scatter(*xy[-1],s=80,c=color,marker="x",zorder=6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Map {scene['scenario']}    density {scene['traffic_density']:.2f}",fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False,fontsize=12)
    fig.savefig(figures/"replay.png",dpi=180)
    pd.concat([records[m][0].loc[choices] for m in methods]).to_csv(bench/"replay-cases.csv",index=False)


if __name__ == "__main__":
    main()
