"""Estimate paired uncertainty for score margins and variance components."""

from signal_common import *


def main():
    p = read(O / "protocol.json")
    rows = read(O / "attribution_rows.json")
    u = np.array([r["user"] for r in rows])
    H = np.array([r["H"] for r in rows])
    variants = list(rows[0]["margin"])
    out = []
    for group, mask in [("All", H >= 0), ("Nonempty", H > 0), ("H=0", H == 0)]:
        vals = np.array(
            [
                [r["margin"][k] for k in variants]
                + [r["variance"][k] for k in variants]
                + [r["cov_uniform_attention"], r["cov_population_personal"]]
                for r in rows
            ]
        )[mask]
        ci = bootstrap(vals, u[mask], reps=p["bootstrap_reps"])
        out.append(
            dict(
                group=group,
                n=int(mask.sum()),
                variants={
                    k: dict(
                        margin_mean=float(vals[:, j].mean()),
                        margin_CI=ci[j],
                        variance_mean=float(vals[:, j + len(variants)].mean()),
                        variance_CI=ci[j + len(variants)],
                    )
                    for j, k in enumerate(variants)
                },
                cov_uniform_attention_CI=ci[-2],
                cov_population_personal_CI=ci[-1],
            )
        )
    save("moment_uncertainty.json", out)
    print("MOMENT_INTERVALS_DONE")


if __name__ == "__main__":
    main()
