"""Discovery report: what do a client's customers actually ask for?

Before onboarding a client, an FDE reads their support inbox. This pipeline does
that on a public stand-in, the Bitext customer support dataset (CDLA-Sharing-1.0,
27 labelled e-commerce intents): sample 2,000 messages, translate them to Korean,
embed both languages with BGE-M3, cluster, name each cluster, and check each one
against what the agent can do today. Bitext's true intents score the clustering
(adjusted Rand index), which a real inbox would not have.
"""
