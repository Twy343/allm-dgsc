# Paired context and SC controls: partial registered block

GSM480, original batch4/seed0, step10 fork, H10080GB. Sixteen completed
configurations from a registered27-condition block; the remaining11 were
deferred by the allocation-time guard. See [table](branches.csv) and the
unaltered `deferred_budget` attempt summary. These are not16 independent samples.

Four basic old/new-context controls reproduce final11/13 with SC retained or
reset once. Two early reversions switch back after step12, before the new13
has been established, and end with11. They must not be described as observed
`11 ->13 ->11` sequences; the separately registered [reversal case](../reversal/README.md)
waits for an actual13 first.

Ten additional conditions retain the original context: SC zeroing at the
arithmetic target, a five-token window, or a distant five-token region; swapping
the2/4 candidates; mixing SC toward4 at alpha0.5/1; mixing toward2 at alpha1;
two alpha1 pulses toward4; canvas-only4; and joint canvas/SC4. Every requested
pulse was delivered. All ten finish with11. At the arithmetic position101,
the next recorded output stays accepted2, including after canvas-only/joint
edits. Local entropy and stopping can still change. The single edit position
is the result in `4/2=2`, not the whole equation or answer region.

This paired evidence is consistent with resistance to these localized edits
under unchanged facts, while the context-update conditions can change the
arithmetic and answer. It does not establish SC irrelevance, hidden-feature
dominance, or general robustness. SC edits under the updated context were
not reached in this allocation; their outcomes are unknown. A deliberately
wrong token followed by a correction prompt is also not established here.

All completed branch artifacts were hash-verified before export; token CSVs
are losslessly gzip-compressed. Native fresh-target/source gates and checkpoint,
hardware, source hashes and plan are archived. Exact executed source bytes are
the same as [reversal source archive](../reversal/execution_sources.json).
Some generations have stray output fragments; scores concern extracted final
numbers. Counts and native stopping are not throughput or full-prose metrics.
