# Hypotheses, written before the first full run

- **H1.** In a total blackout, the most valuable system to keep alive changes with outage length
  for at least one bank type.
- **H2.** The large bank and the small bank get different protection plans.
- **H3.** The formula model agrees with a payment-by-payment simulation within 5%.
- **H4.** With every assumption varied between half and double, the first system to protect stays
  the same in at least 70% of draws for each bank.
- **H5.** A small transformer makes cheaper stand-in decisions than the normal-drift formula once
  balances are over 24 hours old.
- **H6.** The CUSUM detector finds a stuck fraud scorer within 200 payments on average, with a false
  alarm less than once per 100,000 payments.

A failed hypothesis stays in the results.

## Added after the first full run

In the first stand-in run, a simple rule ("same days last month") beat the transformer at every
age. A second version was then added that starts from that rule and learns only the remainder.
The plain transformer stays in the results. This version was not predicted in advance.

## Corrected after a review, 2026-12-23

- **Bug.** Fraud was modelled as a share of payments that grew without limit, so after some days genuine customers
  vanished and refusing them looked free. Keeping login alive then showed a negative saving for the large bank after
  about 5 days. Fraud now comes on top of genuine payments, in the formulas and the simulator.
- **Why the simulator missed it.** It shared the same assumption. Agreement between the two checks the arithmetic, not the model.
- **What changed.** The small bank's switch from login to fraud moved from 18.6 to 35.8 hours, and login is now its
  most valuable single backup. The large bank's order did not change. H4 still fails (60% and 39%).
- **Gap closed.** The detector never noticed a scorer stuck at zero, because it only knew two trained faults.
  `stuck_alarm` finds a scorer frozen at any value.
