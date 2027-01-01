"""Run all experiments and write reports/results.md."""
from advlab.core import *

xtr, xte, ytr, yte = load()
model = train(xtr, ytr)
plain = Softmax(xtr, ytr)
hard = Softmax(xtr, ytr, eps=0.1)
out = ["# Results", "", f"Train {len(ytr)}, test {len(yte)}, seed {SEED}.", "",
       "## 1. Evasion (accuracy)", "",
       "| eps | random noise | FGSM | FGSM, plain softmax | FGSM, adversarially trained |",
       "|---|---|---|---|---|"]
for eps in [0, 0.05, 0.1, 0.15, 0.2]:
    out.append(f"| {eps} | {model.score(noise(xte, eps), yte):.1%} "
               f"| {model.score(fgsm(model, xte, yte, eps), yte):.1%} "
               f"| {plain.score(fgsm(plain, xte, yte, eps), yte):.1%} "
               f"| {hard.score(fgsm(hard, xte, yte, eps), yte):.1%} |")

out += ["", "## 2. Label-flipping poisoning (clean test accuracy)", "",
        "| flipped | no defence | kNN sanitising |", "|---|---|---|"]
for frac in [0, 0.1, 0.2, 0.3, 0.4]:
    bad = flip_labels(ytr, frac)
    out.append(f"| {frac:.0%} | {train(xtr, bad).score(xte, yte):.1%} "
               f"| {train(*knn_sanitise(xtr, bad)).score(xte, yte):.1%} |")

out += ["", "## 3. Backdoor poisoning", "",
        "| poisoned | defence | clean accuracy | backdoor success |", "|---|---|---|---|"]
for frac in [0, 0.02, 0.05, 0.1]:
    px, py = backdoor(xtr, ytr, frac)
    for name, data in [("none", (px, py)), ("kNN", knn_sanitise(px, py))]:
        m = train(*data)
        out.append(f"| {frac:.0%} | {name} | {m.score(xte, yte):.1%} "
                   f"| {backdoor_success(m, xte, yte):.1%} |")

text = "\n".join(out) + "\n"
open("reports/results.md", "w").write(text)
print(text)
