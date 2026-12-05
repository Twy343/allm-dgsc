# Continuous context revision during denoising

One GSM480 prompt, fixed batch4/seed0/focal member3; four branches restored
from the same full step10 state on H100 PCIe 80GB. These are configurations,
not four independent samples. [Branch table](branches.csv).

After step10, change Ben's blue paint from4 to8, retaining SC. The extracted
answer is11 at steps9–10 and becomes13 at step16. After step17, while the
sample remains active and its current answer is verified as13, apply the
registered second event. Native time, RNG and canvas are not reset.

| Second event | SC at second event | Final | First stable final answer after event | Native focal stop |
| --- | --- | --- | --- | --- |
| Hold updated context | Retain | 13 | 18 | 32 |
| Rebind identical updated context | Retain | 13 | 18 | 32 |
| Revert blue paint8 to4 | Retain | 11 | 23 | 32 |
| Revert blue paint8 to4 | Reset once | 11 | 22 | 30 |

The identical-context rebind and hold control have the same full state/trace
SHA256 `962039c885b79fb716331feb99369e642a5bcfa5de6a26169e9d556735b6b65d`.
The rebind actually fired; it is not an undelivered no-op. Both reversions were
delivered after a verified13 and restore the original arithmetic `4/2=2;
2+9=11`, with unaffected yellow subtotal `3*3=9`. Thus the observed trajectory
really contains `11 -> 13 -> 11`, rather than two independent fresh generations.

![Continuous revision](figures/continuous_revision.png)

The same arithmetic token at physical position101 is accepted as2, reopened
at13, and accepted as4 at16. After the second update, it reopens again at19
(retained SC) or18 (reset once), accepting2 at22 or21 respectively. No canvas
token is directly edited in these branches. See [position CSV](position101.csv).

![Repeated reopening](figures/repeated_reopening.png)

The second event was prospectively registered after the first repair was
observed in [round1](../round1/README.md): wait at least seven active iterations
after the first update and require a currently correct13 before switching.
This selected timing is not evidence for arbitrary update times. The initial
SC policy is retained in every branch; only the final reset condition clears
SC once at the second event. Normal SC resumes on subsequent steps.

Final arithmetic is consistent, but whole-output quality is not perfect:
hold/rebind/reuse include a trailing Japanese token, and reuse has a malformed
channel/header fragment. Final-answer accuracy is not complete-response quality.
The figure shows transient parseable1 and gaps where no answer can be parsed;
these are retained, not smoothed. Mean entropy covers all256 raw positions,
including text beyond EOS, and is not a measure of reasoning quality.

`selected_journal.json` preserves original artifact identities; every exported
branch passed validation and hash checks. Token CSVs are losslessly compressed
with gzip; all other evidence bytes are unchanged. `provenance/` records the
checkpoint manifest identity, source hashes, environment, resume chain and
registered67-request plan. A plan is not a completion claim. Full-vocabulary
step logits are not included in this archive. Follow-up SC-edit conditions are
reported separately; this four-branch archive is frozen.

Regenerate the figure with `python -m scripts.plot_context_reversal
results/direction3_context_updates/reversal` (Matplotlib required). Regenerate
the archive from the saved run using `scripts.archive_dynamic_context`; it
validates source artifact hashes before exporting.
